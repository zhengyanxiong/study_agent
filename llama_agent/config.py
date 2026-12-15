"""LlamaIndex 嵌入配置，独立于聊天模型。"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    api_key: str = field(repr=False)
    base_url: str

    @classmethod
    def resolve(cls) -> "EmbeddingConfig | None":
        # 直接调用 search_docs 时也能读取项目配置，不修改进程环境。
        env = dotenv_values(Path(__file__).resolve().parents[1] / ".env")

        def read(name: str) -> str:
            return (os.getenv(name, env.get(name)) or "").strip()

        model = read("EMBEDDING_MODEL") or "text-embedding-3-small"
        key = read("EMBEDDING_API_KEY")
        url = read("EMBEDDING_BASE_URL")
        if url and not key:
            raise ValueError("设置 EMBEDDING_BASE_URL 时请同时设置 EMBEDDING_API_KEY")
        if not key:
            key = read("OPENAI_API_KEY")
            url = read("OPENAI_BASE_URL") or read("OPENAI_API_BASE")
        if not key:
            return None
        url = (url or "https://api.openai.com/v1").rstrip("/")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("请使用不含凭据、查询参数或片段的 HTTP(S) 嵌入服务地址")
        return cls(model=model, api_key=key, base_url=url)
