"""四个决策点的结构化输出模型。

LangChain 的 with_structured_output 直接吃这些 pydantic 模型：
字段名、类型、描述会被翻译成工具 schema 交给模型，
返回值已经过 pydantic 校验，不用再手写 JSON 解析。
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Plan(BaseModel):
    """执行计划。"""

    steps: List[str] = Field(
        min_length=1,
        description="最少必要步骤，每步写清要拿到什么证据，最后提交答案",
    )


class Evaluation(BaseModel):
    """对当前结果的评估。"""

    passed: bool = Field(description="当前结果是否足以完成目标")
    feedback: str = Field(description="不通过时说明缺什么、下一轮怎么改；通过时可简述理由")
    missing_evidence: List[str] = Field(
        default_factory=list, description="只有确需补查知识库时逐项列出缺失的文档或事实。仅缺草稿或需改写时返回空列表"
    )
    needs_other_tools: bool = Field(default=False, description="是否还需要知识库之外的工具验证")
    final_answer: str = Field(default="", description="通过时可直接交付给用户的答案")


class Reflection(BaseModel):
    """失败后的自我反思。"""

    reflection: str = Field(description="具体到动作的改进策略，不要写空话")
    next_action: str = Field(default="", description="下一轮优先尝试的动作")
