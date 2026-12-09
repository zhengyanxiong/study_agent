from __future__ import annotations

from typing import Any, Dict, List, Optional

from common_data import MemoryItem, AgentState, Tool, ToolRegistry



# ==========================================
# 长期记忆接口（后续可替换为真实向量库）
# ==========================================
class LongTermMemory:
    def __init__(self) -> None:
        self._items: List[MemoryItem] = []

    def add(self, item: MemoryItem) -> None:
        self._items.append(item)

    def search(self, query: str, user_id: str, top_k: int = 3) -> List[MemoryItem]:
        # 占位实现：后续替换为 Embedding 向量检索 + 元数据过滤
        keywords = [w.lower() for w in query.split() if len(w) > 1]
        matched: List[tuple[int, MemoryItem]] = []
        for item in self._items:
            if item.user_id != user_id:
                continue
            score = sum(1 for kw in keywords if kw in item.content.lower())
            matched.append((score, item))
        matched.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in matched[:top_k]]


# ==========================================
# 4. 示例工具实现（先用轻量占位逻辑跑通）
# ==========================================
def search_docs_tool(args: Dict[str, Any]) -> str:
    query = args.get("query", "")
    # 占位返回：后续接入真实搜索 API 或本地文档检索
    return f"[Docs Result] 检索关键词 '{query}'：建议先明确边界条件、对比扩展性与维护成本。"


def run_python_tool(args: Dict[str, Any]) -> str:
    code = args.get("code", "")
    # 注意：生产环境切勿直接无隔离 exec；此处仅作骨架演示
    local_ns: Dict[str, Any] = {}
    exec(code, {"__builtins__": __builtins__}, local_ns)
    output = local_ns.get("result", "代码执行完成（未设置 `result` 变量）")
    return f"[Python Output] {output}"


# ==========================================
# 5. Agent 主控制器：Plan + ReAct + Reflexion
# ==========================================
class ResearchDebugAgent:
    def __init__(
        self,
        tools: ToolRegistry,
        memory: LongTermMemory,
        max_trials: int = 2,
        max_steps_per_trial: int = 4,
    ) -> None:
        self.tools = tools
        self.memory = memory
        self.max_trials = max_trials
        self.max_steps_per_trial = max_steps_per_trial

    def _plan(self, state: AgentState, recalled_memories: List[MemoryItem]) -> List[str]:
        # 占位逻辑：后续替换为 LLM 生成子目标步骤
        mem_hint = f"（已参考 {len(recalled_memories)} 条历史记忆）" if recalled_memories else ""
        return [
            f"收集与目标相关的资料或上下文{mem_hint}",
            "执行核心分析或代码验证",
            "整合结论并检查是否满足目标",
        ]

    def _react_step(self, state: AgentState) -> tuple[str, Optional[tuple[str, Dict[str, Any]]]]:
        # 占位逻辑：后续替换为 LLM 根据 state.trajectory 与 tools.schemas() 决定 Thought 与 Act
        step_num = len(state.trajectory) + 1
        thought = f"第 {step_num} 步：围绕目标“{state.goal}”调用检索工具获取基础信息。"
        action = ("search_docs", {"query": state.goal})
        return thought, action

    def _evaluate(self, state: AgentState) -> tuple[bool, str]:
        # 占位逻辑：后续替换为单测结果、规则校验或 LLM Evaluator
        if not state.trajectory:
            return False, "尚未执行任何有效步骤，缺少结果依据。"
        return True, "结果满足当前占位评估条件。"

    def _reflect(self, state: AgentState, feedback: str) -> str:
        # 占位逻辑：后续替换为 LLM 提炼失败原因与改进策略
        reflection = f"针对目标“{state.goal}”，上次尝试未通过原因：{feedback}。下次需先验证输入边界再执行。"
        state.reflections.append(reflection)
        self.memory.add(
            MemoryItem(
                content=reflection,
                memory_type="reflection",
                user_id=state.user_id,
                metadata={"goal": state.goal},
            )
        )
        return reflection

    def run(self, user_id: str, goal: str) -> AgentState:
        recalled = self.memory.search(query=goal, user_id=user_id, top_k=3)
        state = AgentState(user_id=user_id, goal=goal)

        for trial in range(1, self.max_trials + 1):
            state.trajectory.clear()
            state.plan = self._plan(state, recalled)

            for _ in range(self.max_steps_per_trial):
                thought, action = self._react_step(state)
                observation = "无动作可执行"

                if action is not None:
                    tool_name, tool_args = action
                    tool = self.tools.get(tool_name)
                    if tool is None:
                        observation = f"[Error] 未找到工具: {tool_name}"
                    else:
                        observation = tool.run(tool_args)

                state.trajectory.append(
                    {
                        "trial": str(trial),
                        "thought": thought,
                        "action": str(action),
                        "observation": observation,
                    }
                )

                # 简单示例：完成工具调用后进入评估
                if action is not None:
                    break

            passed, feedback = self._evaluate(state)
            if passed:
                last_obs = state.trajectory[-1]["observation"] if state.trajectory else ""
                state.final_answer = f"已完成任务“{goal}”。关键观察：{last_obs}"
                return state

            self._reflect(state, feedback)

        state.final_answer = f"已达到最大尝试次数（{self.max_trials} 次），仍未完全通过评估。"
        return state


# ==========================================
# 6. 本地试跑入口
# ==========================================
if __name__ == "__main__":
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="search_docs",
            description="检索技术文档与方案说明，适合调研与选型分析。",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            func=search_docs_tool,
        )
    )
    registry.register(
        Tool(
            name="run_python",
            description="运行 Python 代码片段并返回 `result` 变量结果，适合计算与逻辑验证。",
            parameters={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            func=run_python_tool,
        )
    )

    ltm = LongTermMemory()
    ltm.add(
        MemoryItem(
            content="用户偏好简洁、可落地的工程方案，优先给出清晰结构与边界说明。",
            memory_type="preference",
            user_id="u_001",
        )
    )

    agent = ResearchDebugAgent(tools=registry, memory=ltm)
    result_state = agent.run(user_id="u_001", goal="对比 Python 异步任务队列方案")

    print("计划步骤:", result_state.plan)
    print("执行轨迹:", result_state.trajectory)
    print("最终输出:", result_state.final_answer)