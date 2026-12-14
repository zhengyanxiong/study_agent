"""工具：用 LangChain 的 StructuredTool 定义，参数 schema 由 pydantic 生成。"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Dict, List

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field


class RunPythonArgs(BaseModel):
    code: str = Field(
        ...,
        min_length=1,
        description="Python 代码片段；计算结果放在 result 变量里，建议不超过 40 行",
    )


class SearchDocsArgs(BaseModel):
    query: str = Field(..., min_length=1, description="检索关键词")


class FinishArgs(BaseModel):
    answer: str = Field(default="", description="最终答案；信息不足时不要调用这个工具")


def search_docs(query: str) -> str:
    # 占位实现：后续换成真实检索组件（向量库 / 搜索 API）
    return f"[Docs Result] 检索关键词 '{query}'：建议先明确边界条件、对比扩展性与维护成本。"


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


def build_tools() -> List[BaseTool]:
    """三个工具：检索、执行代码、结束。

    finish 也做成工具，是为了让模型用同一个动作空间表达「可以收尾了」，
    Agent 在执行前截住它，不会真的跑函数体。
    """
    return [
        StructuredTool.from_function(
            func=search_docs,
            name="search_docs",
            description="检索技术文档与方案说明，适合调研与选型分析。",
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
            description="提交最终答案并结束本轮；没有足够信息时不要调用。",
            args_schema=FinishArgs,
        ),
    ]
