from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Callable

# ==========================================
# 数据结构
# ==========================================

@dataclass
class MemoryItem:
    content: str
    memory_type: str  # 例如: "preference"（偏好）, "reflection"（失败反思）, "fact"（事实结论）
    user_id: str = "default_user"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    user_id: str
    goal: str
    plan: List[str] = field(default_factory=list)
    current_step_idx: int = 0
    trajectory: List[Dict[str, str]] = field(default_factory=list)  # 记录 Thought / Act / Observation
    reflections: List[str] = field(default_factory=list)  # 当前任务跨轮次反思总结
    final_answer: Optional[str] = None
    trial: int = 0
    plan_source: str = "fallback"  # llm / fallback，便于观察控制流来源
    draft_answer: Optional[str] = None
    success: bool = False
    llm_errors: List[str] = field(default_factory=list)  # LLM 失败但已兜底的原因


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[[Dict[str, Any]], str]

    def run(self, args: Dict[str, Any]) -> str:
        # 统一兜底异常：把报错变成 Observation 反馈给 Agent，而不是直接抛异常中断
        try:
            return self.func(args)
        except Exception as exc:
            return f"[Tool Error - {self.name}] {type(exc).__name__}: {exc}"


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]
