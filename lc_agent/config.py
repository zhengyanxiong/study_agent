"""中转站配置：把 RELAY_* / OPENAI_* 环境变量收敛成一个 ChatOpenAI。"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional

from langchain_openai import ChatOpenAI

from model_trace import ModelClient

DEFAULT_MODEL = "deepseek-v4-flash"


class LangChainConfigError(RuntimeError):
    """启动期配置错误，比如缺 Key、超时参数非法。"""


@dataclass
class LangChainConfig:
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 60.0
    temperature: float = 0.0
    max_transport_retries: int = 2

    def resolve(self) -> "LangChainConfig":
        key = self.api_key or os.environ.get("RELAY_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = self.base_url or os.environ.get("RELAY_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        model = (
            self.model
            or os.environ.get("RELAY_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or DEFAULT_MODEL
        )

        if not key:
            raise LangChainConfigError(
                "未配置 API Key：请设置 RELAY_API_KEY / OPENAI_API_KEY，或在 .env 中写入。"
            )
        if self.timeout <= 0:
            raise LangChainConfigError(f"timeout 必须大于 0，当前为 {self.timeout}")
        if self.max_transport_retries < 0:
            raise LangChainConfigError("重试次数不能为负数")

        return replace(
            self,
            model=model,
            api_key=key,
            base_url=url.rstrip("/") if url else None,
        )

    def build_chat_model(self) -> ChatOpenAI:
        """构建 ChatOpenAI。

        max_retries 固定为 0：SDK 自带的隐式重试会和 Runnable.with_retry 叠成
        乘法，日志里看不出到底重试了几次。重试只留一层。
        """
        cfg = self.resolve()
        return ChatOpenAI(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout,
            temperature=cfg.temperature,
            max_retries=0,
            http_client=ModelClient("chat", timeout=cfg.timeout),
        )
