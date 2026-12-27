"""LLM 决策层：用 LangChain 的 runnable 链实现四个决策点。

这一层只负责「给定提示词，拿到结构化结果」，不碰循环、不碰状态。
控制流全部在 agent.py 里，和原生版保持同样的边界。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.tools import BaseTool
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from .config import LangChainConfig
from .prompts import ACT_PROMPT, EVALUATE_PROMPT, PLAN_PROMPT, REFLECT_PROMPT
from .schemas import Evaluation, Plan, Reflection
from .tools import build_tools

logger = logging.getLogger(__name__)

TRANSPORT_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


class LangChainBrain:
    """把 ChatOpenAI 包成四个方法，方便替换成脚本化假实现做测试。"""

    def __init__(
        self,
        config: LangChainConfig,
        tools: Optional[List[BaseTool]] = None,
    ) -> None:
        self.config = config.resolve()
        self.model = config.build_chat_model()
        self.tools = tools or build_tools()

        # 传输层重试交给 Runnable.with_retry，SDK 自带的重试在 config 里关掉了
        retry = dict(
            stop_after_attempt=self.config.max_transport_retries + 1,
            retry_if_exception_type=TRANSPORT_ERRORS,
            wait_exponential_jitter=True,
        )
        self.plan_chain = PLAN_PROMPT | self.model.with_structured_output(Plan).with_retry(**retry)
        self.evaluate_chain = (
            EVALUATE_PROMPT | self.model.with_structured_output(Evaluation).with_retry(**retry)
        )
        self.reflect_chain = (
            REFLECT_PROMPT | self.model.with_structured_output(Reflection).with_retry(**retry)
        )
        self.action_chain = ACT_PROMPT | self.model.bind_tools(
            self.tools, tool_choice="required", parallel_tool_calls=False
        ).with_retry(**retry)
        self.finish_chain = None
        if any(tool.name == "finish" for tool in self.tools):
            self.finish_chain = ACT_PROMPT | self.model.bind_tools(
                self.tools, tool_choice="finish", parallel_tool_calls=False
            ).with_retry(**retry)

    def plan(self, *, goal: str, memories: str) -> List[str]:
        result: Plan = self.plan_chain.invoke({"goal": goal, "memories": memories})
        return [step.strip() for step in result.steps if step.strip()]

    def act(
        self,
        *,
        goal: str,
        trial: int,
        max_trials: int,
        step: int,
        max_steps: int,
        plan: str,
        trajectory: str,
        reflections: str,
        force_finish: bool = False,
    ) -> Tuple[str, List[List[Any]]]:
        chain = self.action_chain
        if self.finish_chain is not None and (
            force_finish or step == max_steps
            or (len(self.tools) == 2 and step > 1 and "[Guard] 本次检索无新增文档" in trajectory)
        ):
            chain = self.finish_chain
        message = chain.invoke(
            {
                "goal": goal,
                "trial": trial,
                "max_trials": max_trials,
                "step": step,
                "max_steps": max_steps,
                "plan": plan,
                "trajectory": trajectory,
                "reflections": reflections,
            }
        )
        thought = (message.content or "").strip()
        calls = [[call["name"], dict(call["args"])] for call in message.tool_calls]
        logger.info(
            "ReAct 决策（LangChain）trial=%d step=%d calls=%s",
            trial,
            step,
            [call[0] for call in calls],
        )
        return thought, calls

    def evaluate(
        self,
        *,
        goal: str,
        plan: str,
        trajectory: str,
        draft_answer: str,
    ) -> Evaluation:
        return self.evaluate_chain.invoke(
            {
                "goal": goal,
                "plan": plan,
                "trajectory": trajectory,
                "draft_answer": draft_answer,
            }
        )

    def reflect(self, *, goal: str, feedback: str, trajectory: str) -> Reflection:
        return self.reflect_chain.invoke(
            {"goal": goal, "feedback": feedback, "trajectory": trajectory}
        )
