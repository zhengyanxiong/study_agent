import logging
from dataclasses import dataclass
import re
from functools import lru_cache
from time import perf_counter
from typing import Literal, Optional

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from pydantic import BaseModel, Field

from .config import EmbeddingConfig

logger = logging.getLogger(__name__)


Module = Literal["queue", "memory", "retrieval"]


class SearchDocsArgs(BaseModel):
    query: str = Field(..., min_length=1, description="检索关键词或问题陈述，建议使用明确的技术术语或编号")
    module: Optional[Module] = Field(
        default=None,
        description="按知识库过滤（queue=任务队列，memory=上下文记忆，retrieval=向量检索）。留空跨库检索",
    )
    doc_type: Optional[Literal["spec", "postmortem"]] = Field(
        default=None,
        description="可选：按文档类型过滤（spec=架构/规范，postmortem=历史故障复盘）。不确定时留空",
    )


class LocalEmbedding(BaseEmbedding):
    """小型示例库离线检索：用相邻字符对是否出现构造二值向量。"""

    vocabulary: dict[str, int]

    @staticmethod
    def terms(text: str) -> list[str]:
        text = text.casefold().strip()
        # 故障编号作为完整词，避免不同故障仅凭公共前缀 INC- 命中。
        parts = re.split(r"(inc-\d+)", text)
        return parts[1::2] + [
            part[i:i + 2] for part in parts[::2] for i in range(len(part) - 1)
        ]

    def _get_text_embedding(self, text: str) -> list[float]:
        vector = [0.0] * (len(self.vocabulary) + 1)
        for term in self.terms(text):
            if term in self.vocabulary:
                vector[self.vocabulary[term]] = 1.0
        if not any(vector):
            vector[-1] = 1.0  # 未命中词表时避免余弦相似度除以零
        return vector

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


@lru_cache(maxsize=1)
def _documents() -> list[Document]:
    return [
        Document(
            id_="SPEC-QUEUE",
            text="任务队列选型：轻量 I/O 任务可用 asyncio + Redis Streams；需要死信队列与强重试建议选 Celery。",
            metadata={"module": "queue", "doc_type": "spec"},
        ),
        Document(
            id_="INC-204",
            text="故障 INC-204：服务重启后重复消费。原因：业务事务已提交，消费者在发送 ACK 前退出，"
                 "消息队列重投未确认的消息，消费端未做幂等校验，导致重复扣减库存。"
                 "修复方案：用订单号和事件类型做幂等唯一约束，消费记录与库存更新在同一事务提交，"
                 "成功后再 ACK，重复投递时跳过已处理的业务。",
            metadata={"module": "queue", "doc_type": "postmortem"},
        ),
        Document(
            id_="SPEC-MEMORY",
            text="上下文窗口治理解析：定期摘要历史工具输出，避免日志撑爆上下文。",
            metadata={"module": "memory", "doc_type": "spec"},
        ),
        Document(
            id_="INC-305",
            text="故障 INC-305：完整日志反复写入历史导致上下文溢出。限制单次工具输出长度，保留摘要和原文引用。",
            metadata={"module": "memory", "doc_type": "postmortem"},
        ),
        Document(
            id_="SPEC-RETRIEVAL",
            text="向量检索规范：文档与查询使用同一嵌入模型，按模块和文档类型过滤后返回最相似的三个片段。",
            metadata={"module": "retrieval", "doc_type": "spec"},
        ),
        Document(
            id_="INC-406",
            text="故障 INC-406：切换嵌入模型后向量维度不一致，查询失败。用新模型重建索引并验证召回后再切换流量。",
            metadata={"module": "retrieval", "doc_type": "postmortem"},
        ),
    ]


@lru_cache(maxsize=2)
def _get_index(config: EmbeddingConfig | None) -> VectorStoreIndex:
    started = perf_counter()
    backend = "local" if config is None else f"openai:{config.model}"
    logger.info("index.build.start backend=%s", backend)
    docs = _documents()
    if config is None:
        terms = sorted({term for doc in docs for term in LocalEmbedding.terms(doc.text)})
        model = LocalEmbedding(vocabulary={term: i for i, term in enumerate(terms)})
    else:
        from model_trace import ModelClient

        # model_name 允许使用 OpenAI 兼容服务的自定义模型名。
        model = OpenAIEmbedding(
            model_name=config.model, api_key=config.api_key, api_base=config.base_url,
            http_client=ModelClient("embedding", timeout=60),
        )
    # 示例文档均为单段，直接作为节点，离线时无需下载分词器。
    index = VectorStoreIndex(docs, embed_model=model)
    logger.info(
        "index.build.complete backend=%s documents=%d elapsed_ms=%.1f",
        backend,
        len(docs),
        (perf_counter() - started) * 1000,
    )
    return index


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    module: str
    doc_type: str
    content: str

    def render(self) -> str:
        metadata = {"module": self.module, "doc_type": self.doc_type}
        return f"[{self.doc_id}] {metadata} -> {self.content}"


def incident_ids(query: str) -> set[str]:
    return set(re.findall(r"(?<![A-Z0-9])INC-\d+(?![A-Z0-9])", query.upper()))


def _render(nodes) -> tuple[str, list[RetrievedDoc]]:
    if not nodes:
        return "未检索到匹配文档；建议放宽 module/doc_type 过滤条件或调整 query 关键词后重试。", []
    docs = [RetrievedDoc(node.node_id, node.metadata["module"], node.metadata["doc_type"],
                         node.get_content().strip()) for node in nodes]
    return "\n".join(doc.render() for doc in docs), docs


def search_docs(
    query: str,
    module: Optional[Module] = None,
    doc_type: Optional[Literal["spec", "postmortem"]] = None,
    *,
    offline: bool = False,
) -> str:
    """保留直接调用的文本接口。"""
    return search_with_documents(query, module, doc_type, offline=offline)[0]


def search_with_documents(
    query: str,
    module: Optional[Module] = None,
    doc_type: Optional[Literal["spec", "postmortem"]] = None,
    *,
    offline: bool = False,
) -> tuple[str, list[RetrievedDoc]]:
    """一次检索同时提供工具文本与结构化证据。"""
    started = perf_counter()
    stage = "filters"
    try:
        logger.info(
            "search.start query_length=%d module=%s doc_type=%s offline_requested=%s",
            len(query), module or "*", doc_type or "*", offline,
        )
        ids = incident_ids(query)
        if ids:
            matches = [
                doc for doc in _documents() if doc.node_id in ids
                and (module is None or doc.metadata["module"] == module)
                and (doc_type is None or doc.metadata["doc_type"] == doc_type)
            ]
            logger.info("search.complete matches=%d mode=exact elapsed_ms=%.1f",
                        len(matches), (perf_counter() - started) * 1000)
            return _render(matches)

        filter_items = []
        if module is not None:
            filter_items.append(
                MetadataFilter(key="module", value=module, operator=FilterOperator.EQ)
            )
        if doc_type is not None:
            filter_items.append(
                MetadataFilter(key="doc_type", value=doc_type, operator=FilterOperator.EQ)
            )

        filters = (
            MetadataFilters(condition=FilterCondition.AND, filters=filter_items)
            if filter_items
            else None
        )

        stage = "config"
        config = None if offline else EmbeddingConfig.resolve()
        local = config is None
        stage = "index"
        cache_before = _get_index.cache_info()
        index = _get_index(config)
        cache_after = _get_index.cache_info()
        cache_status = "hit" if cache_after.hits > cache_before.hits else "miss"
        logger.info(
            "search.index_ready backend=%s cache=%s",
            "local" if local else "openai",
            cache_status,
        )
        stage = "retrieve"
        retrieval_started = perf_counter()
        retriever = index.as_retriever(similarity_top_k=3, filters=filters)
        results = retriever.retrieve(query)
        candidates = len(results)
        if local:
            results = [item for item in results if item.score and item.score > 0]
        logger.info(
            "search.retrieve candidates=%d retained=%d elapsed_ms=%.1f",
            candidates, len(results), (perf_counter() - retrieval_started) * 1000,
        )

        stage = "format"
        for idx, item in enumerate(results, start=1):
            meta = item.node.metadata or {}
            logger.info(
                "search.hit rank=%d score=%s module=%s doc_type=%s node_id=%s",
                idx, round(item.score, 4) if item.score is not None else None,
                meta.get("module"), meta.get("doc_type"), item.node.node_id,
            )
        logger.info(
            "search.complete matches=%d elapsed_ms=%.1f",
            len(results),
            (perf_counter() - started) * 1000,
        )
        return _render([item.node for item in results])
    except Exception as exc:
        logger.error(
            "search.failed stage=%s error=%s module=%s doc_type=%s elapsed_ms=%.1f",
            stage, type(exc).__name__,
            module or "*",
            doc_type or "*",
            (perf_counter() - started) * 1000,
        )
        # 远端异常可能携带请求信息，不把原文传给 Agent。
        detail = str(exc) if stage == "config" else f"stage={stage}"
        return f"[Tool Error - search_docs] {type(exc).__name__}: {detail}", []
