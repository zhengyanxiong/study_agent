"""阶段一：原生 Python 个人开发助手（Plan + ReAct + Reflexion）。

控制流边界（刻意保持透明，不引入框架与自造状态机）：
    recall -> trial(max_trials)
        -> plan（LLM，失败则本地兜底）
        -> step(max_steps_per_trial)
            -> react（LLM 选一个工具，失败则本地兜底）
            -> 本地校验工具参数 -> 执行工具 -> Observation
            -> 重复动作 / finish 时提前结束本轮
        -> evaluate（LLM，失败则规则兜底）
        -> 未通过则 reflect 并进入下一 trial

所有 LLM 调用都走 llm_relay.RelayLLM：base_url / timeout / 传输重试 /
JSON 提取 / 本地 Schema 校验 / 校验失败回灌，均在该模块内完成。
本模块只消费“已校验的 dict”，因此模型输出异常不会打断控制流。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Protocol, Tuple

from common_data import AgentState, MemoryItem, Tool, ToolRegistry
from llm_relay import (
    DEFAULT_JSON_SYSTEM_INSTRUCTION,
    LLMResult,
    RelayConfigError,
    RelayLLM,
    validate_data,
)

logger = logging.getLogger(__name__)

MAX_PLAN_STEPS = 6
PROMPT_OBSERVATION_LIMIT = 300

# ==========================================
# 本地 Schema：模型输出必须先过这一层
# ==========================================
PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        }
    },
}

ACTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["thought", "action"],
    "properties": {
        "thought": {"type": "string", "minLength": 1},
        "action": {
            "type": "object",
            "required": ["tool", "args"],
            "properties": {
                "tool": {"type": "string", "minLength": 1},
                "args": {"type": "object"},
            },
        },
    },
}

EVALUATION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["passed", "feedback"],
    "properties": {
        "passed": {"type": "boolean"},
        "feedback": {"type": "string"},
        "final_answer": {"type": "string"},
    },
}

REFLECTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["reflection"],
    "properties": {
        "reflection": {"type": "string", "minLength": 1},
        "next_action": {"type": "string"},
    },
}


class JSONGenerator(Protocol):
    """便于测试替换的最小 LLM 协议；RelayLLM 实现了它。"""

    def generate_json(
        self,
        system_instruction: str,
        prompt: str,
        schema: Dict[str, Any],
        max_retries: Optional[int] = None,
        purpose: str = "",
    ) -> LLMResult:
        ...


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
        matched: List[Tuple[int, MemoryItem]] = []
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
    # 注意：生产环境切勿直接无隔离 exec；此处仅作骨架演示。
    # globals 与 locals 必须用同一个 dict，否则 exec 内定义的函数/变量
    # 在推导式或函数体里会看不到，典型报错是 NameError。
    namespace: Dict[str, Any] = {"__builtins__": __builtins__}
    stdout = io.StringIO()
    stderr = io.StringIO()
    # 捕获代码里的 print，避免污染 CLI/JSON 输出，同时把输出回灌给模型
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exec(code, namespace)

    result = namespace.get("result", "代码执行完成（未设置 `result` 变量）")
    parts = [f"[Python Output] {result}"]
    if stdout.getvalue().strip():
        parts.append(f"stdout:\n{stdout.getvalue().strip()}")
    if stderr.getvalue().strip():
        parts.append(f"stderr:\n{stderr.getvalue().strip()}")
    return "\n".join(parts)


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="search_docs",
            description="检索技术文档与方案说明，适合调研与选型分析。",
            parameters={
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string", "minLength": 1}},
            },
            func=search_docs_tool,
        )
    )
    registry.register(
        Tool(
            name="run_python",
            description="运行 Python 代码片段并返回 `result` 变量结果，适合计算与逻辑验证。",
            parameters={
                "type": "object",
                "required": ["code"],
                "properties": {"code": {"type": "string", "minLength": 1}},
            },
            func=run_python_tool,
        )
    )
    return registry


# ==========================================
# 5. Agent 主控制器：Plan + ReAct + Reflexion
# ==========================================
class ResearchDebugAgent:
    def __init__(
        self,
        tools: ToolRegistry,
        memory: LongTermMemory,
        llm: Optional[JSONGenerator] = None,
        max_trials: int = 2,
        max_steps_per_trial: int = 4,
    ) -> None:
        self.tools = tools
        self.memory = memory
        self.llm = llm
        self.max_trials = max_trials
        self.max_steps_per_trial = max_steps_per_trial

    # ---------- LLM 调用统一入口：任何失败都转成 None + 记录 ----------
    def _ask_json(
        self,
        state: AgentState,
        schema: Dict[str, Any],
        prompt: str,
        purpose: str,
    ) -> Optional[Dict[str, Any]]:
        if self.llm is None:
            return None

        try:
            result = self.llm.generate_json(
                system_instruction=DEFAULT_JSON_SYSTEM_INSTRUCTION,
                prompt=prompt,
                schema=schema,
                purpose=purpose,
            )
        except Exception as exc:  # noqa: BLE001 - 兜底优先，绝不让模型层打断控制流
            message = f"{purpose}: {type(exc).__name__}: {exc}"
            state.llm_errors.append(message)
            logger.warning("LLM 调用异常，已降级：%s", message)
            return None

        if not result.ok or result.data is None:
            message = f"{purpose}: {result.error or '未知错误'}"
            state.llm_errors.append(message)
            logger.warning("LLM 输出不可用，已降级：%s", message)
            return None

        return result.data

    # ---------- 文本格式化 ----------
    @staticmethod
    def _current_trial_items(state: AgentState) -> List[Dict[str, str]]:
        return [item for item in state.trajectory if item.get("trial") == str(state.trial)]

    @staticmethod
    def _truncate(text: Any, limit: int = PROMPT_OBSERVATION_LIMIT) -> str:
        value = str(text)
        return value if len(value) <= limit else value[:limit] + "…（截断）"

    def _format_trajectory(self, state: AgentState, limit: int = 6) -> str:
        # 只把“当前 trial”的轨迹喂给模型，历史轮次已由 reflections 提炼；
        # state.trajectory 本身保留所有轮次，便于 CLI/调试追溯。
        items = self._current_trial_items(state)
        if not items:
            return "（尚无执行记录）"
        lines: List[str] = []
        for item in items[-limit:]:
            lines.append(
                f"- trial={item.get('trial')} step={item.get('step')} "
                f"thought={self._truncate(item.get('thought', ''), 160)} | "
                f"action={self._truncate(item.get('action', ''), 160)} | "
                f"observation={self._truncate(item.get('observation', ''))}"
            )
        return "\n".join(lines)

    def _format_memories(self, recalled: List[MemoryItem]) -> str:
        if not recalled:
            return "（无相关历史记忆）"
        return "\n".join(f"- [{item.memory_type}] {item.content}" for item in recalled)

    def _format_tools(self) -> str:
        return json.dumps(self.tools.schemas(), ensure_ascii=False, indent=2)

    # ---------- 1) Plan ----------
    def _plan(self, state: AgentState, recalled: List[MemoryItem]) -> List[str]:
        prompt = (
            "阶段：计划（Plan）\n"
            f"用户目标：{state.goal}\n"
            f"历史记忆：\n{self._format_memories(recalled)}\n\n"
            "请把目标拆成 2-5 个可执行步骤，步骤要具体、可验证，"
            "并说明每一步要拿到什么证据。只输出 JSON，如 {\"steps\": [\"...\"]}。"
        )
        data = self._ask_json(state, PLAN_SCHEMA, prompt, purpose="plan")
        if data is not None:
            steps = [str(step).strip() for step in data.get("steps", []) if str(step).strip()]
            if steps:
                state.plan_source = "llm"
                state.plan = steps[:MAX_PLAN_STEPS]
                logger.info("计划生成成功（LLM，%d 步）：%s", len(state.plan), state.plan)
                return state.plan

        # 兜底：不依赖模型的确定性计划
        mem_hint = f"（已参考 {len(recalled)} 条历史记忆）" if recalled else ""
        state.plan_source = "fallback"
        state.plan = [
            f"收集与目标相关的资料或上下文{mem_hint}",
            "执行核心分析或代码验证",
            "整合结论并检查是否满足目标",
        ]
        logger.info("计划使用本地兜底（%d 步）", len(state.plan))
        return state.plan

    # ---------- 2) ReAct ----------
    def _fallback_action(self, state: AgentState) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._current_trial_items(state) and self.tools.get("search_docs") is not None:
            return "search_docs", {"query": state.goal}
        return None

    def _react_step(
        self,
        state: AgentState,
        step_index: int,
    ) -> Tuple[str, Optional[Tuple[str, Dict[str, Any]]], str]:
        prompt = (
            "阶段：单步决策（ReAct）\n"
            f"用户目标：{state.goal}\n"
            f"当前轮次：trial {state.trial}/{self.max_trials}，"
            f"本轮第 {step_index}/{self.max_steps_per_trial} 步\n"
            f"当前计划：\n"
            + "\n".join(f"{i}. {step}" for i, step in enumerate(state.plan, start=1))
            + f"\n\n已执行轨迹：\n{self._format_trajectory(state)}\n"
            f"\n历史反思：\n"
            + ("\n".join(f"- {item}" for item in state.reflections[-2:]) or "（无）")
            + f"\n\n可用工具 Schema：\n{self._format_tools()}\n\n"
            "请决定下一步：只调用一个工具，给出 thought 与 action。"
            "args 只放执行该工具所需的最小参数，禁止把大段报告或完整代码塞进 args"
            "（run_python 的 code 建议不超过 40 行）。"
            "若已有足够信息可以回答，使用 "
            "{\"tool\": \"finish\", \"args\": {\"answer\": \"最终答案\"}}；"
            "不要重复已经执行过且没有新信息的动作。\n"
            "输出格式：{\"thought\": \"...\", \"action\": {\"tool\": \"...\", \"args\": {...}}}"
        )

        data = self._ask_json(state, ACTION_SCHEMA, prompt, purpose="react")
        if data is not None:
            thought = str(data.get("thought", "")).strip() or "（模型未给出思考）"
            action_data = data.get("action", {})
            tool_name = str(action_data.get("tool", "")).strip()
            tool_args = action_data.get("args", {})
            if tool_name and isinstance(tool_args, dict):
                logger.info(
                    "ReAct 决策（LLM）trial=%d step=%d tool=%s",
                    state.trial,
                    step_index,
                    tool_name,
                )
                return thought, (tool_name, tool_args), "llm"

        action = self._fallback_action(state)
        if action is None:
            logger.info("LLM 不可用且无兜底动作，本轮提前结束")
            return "（兜底）没有可执行的下一步动作。", None, "fallback"

        logger.info("ReAct 决策使用本地兜底：tool=%s", action[0])
        return f"（兜底）先调用 {action[0]} 获取基础信息。", action, "fallback"

    # ---------- 3) 工具执行 + 参数校验 ----------
    def _execute_action(
        self,
        state: AgentState,
        tool_name: str,
        tool_args: Dict[str, Any],
    ) -> Tuple[str, bool]:
        if tool_name == "finish":
            answer = str(tool_args.get("answer", "")).strip()
            state.draft_answer = answer or None
            if answer:
                observation = f"[Finish] 已提交草稿答案（{len(answer)} 字符），内容见最终输出。"
            else:
                observation = "[Finish] 模型判断可以结束，但未给出答案。"
            logger.info("模型请求结束本轮：draft_answer=%s", bool(answer))
            return observation, True

        tool = self.tools.get(tool_name)
        if tool is None:
            return f"[Error] 未找到工具: {tool_name}", False

        valid, error = validate_data(tool_args, tool.parameters, path=f"$.{tool_name}.args")
        if not valid:
            # 参数错误不执行工具，作为 Observation 回灌，让下一轮有机会修正
            return f"[Validation] 工具参数不符合 Schema: {error}", False

        observation = tool.run(tool_args)
        logger.info(
            "工具执行完成 tool=%s observation=%s",
            tool_name,
            self._truncate(observation, 120),
        )
        return observation, False

    # ---------- 4) 单轮步骤循环 ----------
    def _run_trial_steps(self, state: AgentState) -> None:
        seen_actions: set[str] = set()

        for step_index in range(1, self.max_steps_per_trial + 1):
            state.current_step_idx = step_index
            thought, action, source = self._react_step(state, step_index)

            if action is None:
                state.trajectory.append(
                    {
                        "trial": str(state.trial),
                        "step": str(step_index),
                        "source": source,
                        "thought": thought,
                        "action": "None",
                        "observation": "无动作可执行，结束本轮。",
                    }
                )
                break

            tool_name, tool_args = action
            signature = json.dumps(
                {"tool": tool_name, "args": tool_args},
                ensure_ascii=False,
                sort_keys=True,
            )
            if signature in seen_actions:
                state.trajectory.append(
                    {
                        "trial": str(state.trial),
                        "step": str(step_index),
                        "source": source,
                        "thought": thought,
                        "action": signature,
                        "observation": "[Guard] 检测到重复动作，提前结束本轮以避免空转。",
                    }
                )
                logger.warning("检测到重复动作，提前结束 trial=%d", state.trial)
                break
            seen_actions.add(signature)

            observation, should_finish = self._execute_action(state, tool_name, tool_args)
            state.trajectory.append(
                {
                    "trial": str(state.trial),
                    "step": str(step_index),
                    "source": source,
                    "thought": thought,
                    "action": json.dumps(action, ensure_ascii=False),
                    "observation": observation,
                }
            )
            if should_finish:
                break

    # ---------- 5) Evaluate ----------
    @staticmethod
    def _observation_is_usable(observation: str) -> bool:
        blocked_prefixes = ("[Error", "[Tool Error", "[Validation", "[Guard", "[Finish")
        text = observation.strip()
        if not text or text.startswith(blocked_prefixes):
            return False
        # 兜底路径的“无动作可执行”只是一条控制流记录，不能当作结果依据
        return not text.startswith("无动作可执行")

    def _fallback_evaluate(self, state: AgentState) -> Tuple[bool, str]:
        current_items = self._current_trial_items(state)
        if not current_items:
            return False, "尚未执行任何有效步骤，缺少结果依据。"
        if state.draft_answer:
            return True, "本地兜底评估：模型已给出草稿答案，且轨迹可追溯。"
        for item in reversed(current_items):
            if self._observation_is_usable(item.get("observation", "")):
                return True, "本地兜底评估：已获得有效工具观察，且轨迹可追溯。"
        return False, "本地兜底评估：所有工具调用均失败或没有产生可用观察。"

    def _evaluate(self, state: AgentState) -> Tuple[bool, str, Optional[str]]:
        prompt = (
            "阶段：结果评估（Evaluate）\n"
            f"用户目标：{state.goal}\n"
            f"计划：\n"
            + "\n".join(f"{i}. {step}" for i, step in enumerate(state.plan, start=1))
            + f"\n\n执行轨迹：\n{self._format_trajectory(state, limit=10)}\n"
            f"\n模型草稿答案：{state.draft_answer or '（无）'}\n\n"
            "请判断当前结果是否足以完成目标。若通过，给出可直接交付给用户的 final_answer；"
            "若不通过，feedback 必须指出缺什么、下一轮怎么改。"
            '输出格式：{"passed": true, "feedback": "...", "final_answer": "..."}'
        )
        data = self._ask_json(state, EVALUATION_SCHEMA, prompt, purpose="evaluate")
        if data is not None:
            passed = bool(data.get("passed"))
            feedback = str(data.get("feedback", "")).strip() or (
                "模型判定通过。" if passed else "模型判定未通过，但未给出原因。"
            )
            final_answer = str(data.get("final_answer", "")).strip() or state.draft_answer
            logger.info("评估（LLM）passed=%s feedback=%s", passed, self._truncate(feedback, 160))
            return passed, feedback, final_answer

        passed, feedback = self._fallback_evaluate(state)
        logger.info("评估使用本地兜底：passed=%s feedback=%s", passed, feedback)
        return passed, feedback, state.draft_answer

    # ---------- 6) Reflexion ----------
    def _reflect(self, state: AgentState, feedback: str) -> str:
        prompt = (
            "阶段：失败反思（Reflect）\n"
            f"用户目标：{state.goal}\n"
            f"本轮失败反馈：{feedback}\n"
            f"本轮轨迹：\n{self._format_trajectory(state, limit=10)}\n\n"
            "请提炼一条可执行的改进策略，避免下一轮重复同样的错误。"
            '输出格式：{"reflection": "...", "next_action": "..."}'
        )
        data = self._ask_json(state, REFLECTION_SCHEMA, prompt, purpose="reflect")
        if data is not None:
            reflection = str(data.get("reflection", "")).strip()
            if reflection:
                logger.info("反思（LLM）：%s", self._truncate(reflection, 200))
            else:
                reflection = ""
        else:
            reflection = ""

        if not reflection:
            reflection = (
                f"针对目标“{state.goal}”，上次尝试未通过原因：{feedback}。"
                "下次需先验证输入边界，并在每个工具调用后检查观察是否真的推进了目标。"
            )
            logger.info("反思使用本地兜底：%s", self._truncate(reflection, 200))

        state.reflections.append(reflection)
        self.memory.add(
            MemoryItem(
                content=reflection,
                memory_type="reflection",
                user_id=state.user_id,
                metadata={"goal": state.goal, "trial": state.trial},
            )
        )
        return reflection

    # ---------- 7) 主循环 ----------
    @staticmethod
    def _compose_final_answer(
        state: AgentState,
        final_answer: Optional[str],
    ) -> str:
        if final_answer and final_answer.strip():
            return final_answer.strip()
        if state.draft_answer and state.draft_answer.strip():
            return state.draft_answer.strip()

        for item in reversed(state.trajectory):
            observation = item.get("observation", "")
            if ResearchDebugAgent._observation_is_usable(observation):
                return f"已完成任务“{state.goal}”。关键观察：{observation}"
        return f"已完成任务“{state.goal}”，但没有产生可展示的观察结果。"

    def run(self, user_id: str, goal: str) -> AgentState:
        recalled = self.memory.search(query=goal, user_id=user_id, top_k=3)
        state = AgentState(user_id=user_id, goal=goal)
        logger.info(
            "任务开始 user_id=%s goal=%s recalled=%d llm=%s",
            user_id,
            goal,
            len(recalled),
            "on" if self.llm is not None else "off",
        )

        last_feedback = ""
        for trial in range(1, self.max_trials + 1):
            state.trial = trial
            state.draft_answer = None
            logger.info("trial %d/%d 开始", trial, self.max_trials)

            self._plan(state, recalled)
            self._run_trial_steps(state)

            passed, feedback, final_answer = self._evaluate(state)
            last_feedback = feedback
            if passed:
                state.final_answer = self._compose_final_answer(state, final_answer)
                state.success = True
                logger.info("trial %d 通过评估，任务完成", trial)
                self.memory.add(
                    MemoryItem(
                        content=state.final_answer,
                        memory_type="fact",
                        user_id=user_id,
                        metadata={"goal": goal, "trial": trial},
                    )
                )
                return state

            self._reflect(state, feedback)

        state.final_answer = (
            f"已达到最大尝试次数（{self.max_trials} 次），仍未完全通过评估。"
            f"最后一次反馈：{last_feedback}"
        )
        state.success = False
        logger.warning("达到最大尝试次数，任务未通过评估")
        return state


# ==========================================
# 6. 本地试跑入口
# ==========================================
def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_dotenv_safely() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.debug("未安装 python-dotenv，跳过 .env 加载")
        return
    load_dotenv()


def build_default_memory() -> LongTermMemory:
    memory = LongTermMemory()
    memory.add(
        MemoryItem(
            content="用户偏好简洁、可落地的工程方案，优先给出清晰结构与边界说明。",
            memory_type="preference",
            user_id="u_001",
        )
    )
    return memory


def _print_state(state: AgentState) -> None:
    print("=" * 72)
    print(f"目标：{state.goal}")
    print(f"结果：{'成功' if state.success else '未完成'}（trial={state.trial}）")
    print(f"计划（来源：{state.plan_source}）：")
    for index, step in enumerate(state.plan, start=1):
        print(f"  {index}. {step}")

    print("执行轨迹：")
    for item in state.trajectory:
        print(
            f"  trial={item.get('trial')} step={item.get('step')} "
            f"[{item.get('source')}]"
        )
        print(f"    thought    : {ResearchDebugAgent._truncate(item.get('thought'), 300)}")
        print(f"    action     : {ResearchDebugAgent._truncate(item.get('action'), 300)}")
        print(
            "    observation: "
            f"{ResearchDebugAgent._truncate(item.get('observation'), 600)}"
        )

    if state.reflections:
        print("反思记录：")
        for index, reflection in enumerate(state.reflections, start=1):
            print(f"  {index}. {reflection}")

    if state.llm_errors:
        print("LLM 降级记录：")
        for error in state.llm_errors:
            print(f"  - {error}")

    print("-" * 72)
    print(f"最终输出：\n{state.final_answer}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段一：原生 Python 个人开发助手（Plan + ReAct + Reflexion）",
    )
    parser.add_argument("goal", nargs="?", default="用 Python 计算 1 到 100 的平方和，并给出结果")
    parser.add_argument("--model", default=None, help="中转站模型名，默认读取 RELAY_MODEL")
    parser.add_argument("--timeout", type=float, default=60.0, help="单次请求超时（秒）")
    parser.add_argument("--max-trials", type=int, default=2, help="最大反思重试轮次")
    parser.add_argument("--max-steps", type=int, default=4, help="每轮最大 ReAct 步数")
    parser.add_argument("--offline", action="store_true", help="不调用 LLM，只跑本地兜底流程")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出完整状态")
    parser.add_argument("--verbose", action="store_true", help="输出控制流与模型调用日志")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    _load_dotenv_safely()

    llm: Optional[RelayLLM] = None
    if args.offline:
        print("[Info] --offline 已启用：只验证控制流与本地兜底。", file=sys.stderr)
    else:
        try:
            llm = RelayLLM(model=args.model, timeout=args.timeout)
        except RelayConfigError as exc:
            print(f"[Warn] 未启用 LLM：{exc}", file=sys.stderr)
            print("[Warn] 本次将使用本地兜底流程。", file=sys.stderr)

    agent = ResearchDebugAgent(
        tools=build_default_registry(),
        memory=build_default_memory(),
        llm=llm,
        max_trials=args.max_trials,
        max_steps_per_trial=args.max_steps,
    )
    state = agent.run(user_id="u_001", goal=args.goal)

    if args.json:
        print(json.dumps(asdict(state), ensure_ascii=False, indent=2))
    else:
        _print_state(state)
    return 0 if state.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
