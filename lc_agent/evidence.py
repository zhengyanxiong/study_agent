"""一次 run 内的知识库证据，保留首次命中的来源，任务结束后释放。"""

from dataclasses import dataclass, field

from llama_agent.llama import RetrievedDoc, SearchDocsArgs, incident_ids


@dataclass(frozen=True)
class Evidence:
    document: RetrievedDoc
    query: str
    trial: int
    step: int


@dataclass
class EvidenceStore:
    documents: dict[str, Evidence] = field(default_factory=dict)
    queries: dict[str, list[str]] = field(default_factory=dict)

    def lookup(self, args: SearchDocsArgs) -> list[str]:
        # 索引、离线模式和 top_k 在单次任务内固定。语义查询必须连同过滤条件完全一致。
        key = args.model_dump_json()
        if key in self.queries:
            return self.queries[key]
        # 与 LlamaIndex 的精确编号分支保持一致，不用关键词推断语义等价。
        ids = incident_ids(args.query)
        if not ids or not ids.issubset(self.documents):
            return []
        for doc_id in ids:
            doc = self.documents[doc_id].document
            if (args.module and args.module != doc.module) or (args.doc_type and args.doc_type != doc.doc_type):
                return []
        return sorted(ids)

    def record(self, args: SearchDocsArgs, docs: list[RetrievedDoc], trial: int, step: int) -> list[RetrievedDoc]:
        fresh = []
        if docs:
            self.queries[args.model_dump_json()] = [doc.doc_id for doc in docs]
        for doc in docs:
            if doc.doc_id not in self.documents:
                self.documents[doc.doc_id] = Evidence(doc, args.query, trial, step)
                fresh.append(doc)
        return fresh

    def prior_context(self, trial: int) -> str:
        # 仅包含先前轮次，保证同一轮内前缀稳定。当前轮新增正文由轨迹提供。
        lines = [f"trial={e.trial} step={e.step} {e.document.render()}"
                 for e in self.documents.values() if e.trial < trial]
        return "已有知识库原文（复用，勿重复查询）：\n" + "\n".join(lines) if lines else ""
