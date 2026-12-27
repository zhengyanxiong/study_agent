"""工具：用 LangChain 的 StructuredTool 定义，参数 schema 由 pydantic 生成。"""

from __future__ import annotations

import contextlib
import io
from functools import partial
from typing import Any, Dict, List

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from llama_agent.llama import SearchDocsArgs, search_with_documents


class RunPythonArgs(BaseModel):
    code: str = Field(
        ...,
        min_length=1,
        description="Python 代码片段；计算结果放在 result 变量里，建议不超过 40 行",
    )


class FinishArgs(BaseModel):
    answer: str = Field(min_length=1, description="非空答案，明确区分已知结论和缺失信息")


def run_python(code: str) -> str:
    # globals 与 locals 必须是同一个 dict，否则 exec 里定义的函数在推导式中会 NameError
    namespace: Dict[str, Any] = {"__builtins__": __builtins__}
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exec(code, namespace)

    result = namespace.get("result", "代码执行完成（未设置 result 变量）")
    parts = [f"[Python Output] {result}"]
    if stdout.getvalue().strip():
        parts.append(f"stdout:\n{stdout.getvalue().strip()}")
    if stderr.getvalue().strip():
        parts.append(f"stderr:\n{stderr.getvalue().strip()}")
    return "\n".join(parts)


def finish(answer: str = "") -> str:
    return "[Finish] 已提交最终答案。"


def build_tools(*, offline: bool = False, docs_only: bool = False) -> List[BaseTool]:
    """三个工具：检索、执行代码、结束。

    finish 也做成工具，是为了让模型用同一个动作空间表达「可以收尾了」，
    Agent 在执行前截住它，不会真的跑函数体。
    """
    tools = [
        StructuredTool.from_function(
            func=partial(search_with_documents, offline=True) if offline else search_with_documents,
            response_format="content_and_artifact",
            name="search_docs",
            description="检索任务队列(queue)、上下文记忆(memory)、向量检索(retrieval)。"
                        "可筛选规范(spec)或复盘(postmortem)。含故障编号时精确查找，否则返回最相近的至多三条。"
                        "每行是[稳定编号]、元数据和该条完整正文，无另一个详情接口。",
            args_schema=SearchDocsArgs,
        ),
        StructuredTool.from_function(
            func=run_python,
            name="run_python",
            description="运行 Python 代码片段并返回 result 变量的结果，适合计算与逻辑验证。",
            args_schema=RunPythonArgs,
        ),
        StructuredTool.from_function(
            func=finish,
            name="finish",
            description="证据充分时立即提交答案；最后一步提交已有结论并标明缺口，禁止编造。",
            args_schema=FinishArgs,
        ),
    ]
    return [tool for tool in tools if tool.name != "run_python"] if docs_only else tools
