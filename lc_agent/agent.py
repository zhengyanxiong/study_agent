"""Plan + ReAct + Reflexion 的 LangChain 版。

和原生版的结构一一对应：
    recall -> trial(max_trials)
        -> plan
        -> step(max_steps_per_trial): react -> 执行工具 -> Observation
        -> evaluate -> 未通过则 reflect 并进入下一 trial

LangChain 替掉的是模型调用、工具 schema、JSON 解析这几段；
循环、失败分支、状态流转仍然写在这里，没有被框架收走。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from pydantic import ValidationError

from common_data import AgentState, MemoryItem

from llama_agent.llama import SearchDocsArgs
from .evidence import EvidenceStore
from .memory import LongTermMemory
from .schemas import Evaluation, Reflection
from model_trace import stage

logger = logging.getLogger(__name__)

MAX_PLAN_STEPS = 6
PROMPT_OBSERVATION_LIMIT = 1200
TRAJECTORY_LIMIT = 6
EMPTY_FINISH = "finish 必须提供非空 answer"


@dataclass
class ResearchState(AgentState):
    status: str = "FAILED"
    evidence: EvidenceStore = field(default_factory=EvidenceStore)
    missing_evidence: list[str] = field(default_factory=list)
    needs_other_tools: bool = False
    retry_context: str = ""


class Brain(Protocol):
    """四个决策点；LangChainBrain 和测试里的假实现都满足它。"""

    def plan(self, *, goal: str, memories: str) -> List[str]:
        ...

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
        ...

    def evaluate(
        self,
        *,
        goal: str,
        plan: str,
        trajectory: str,
        draft_answer: str,
    ) -> Evaluation:
        ...

    def reflect(self, *, goal: str, feedback: str, trajectory: str) -> Reflection:
        ...


def _truncate(text: Any, limit: int = PROMPT_OBSERVATION_LIMIT) -> str:
    value = str(text)
    return value if len(value) <= limit else value[:limit] + "…（截断）"


class LangChainResearchAgent:
    def __init__(
        self,
        tools: List[Any],
        memory: LongTermMemory,
        brain: Optional[Brain] = None,
        max_trials: int = 2,
        max_steps_per_trial: int = 4,
    ) -> None:
        self.tools = {tool.name: tool for tool in tools}
        self.docs_only = set(self.tools) == {"search_docs", "finish"}
        self.memory = memory
        self.brain = brain
        self.max_trials = max_trials
        self.max_steps_per_trial = max_steps_per_trial

    # ---------- 记录与格式化 ----------
    @staticmethod
    def _record(state: AgentState, purpose: str, exc: Exception) -> None:
        message = f"{purpose}: {type(exc).__name__}: {exc}"
        state.llm_errors.append(message)
        logger.warning("LLM 调用异常，已降级：%s", _truncate(message, 200))

    @staticmethod
    def _current_trial_items(state: AgentState) -> List[Dict[str, str]]:
        return [item for item in state.trajectory if item.get("trial") == str(state.trial)]

    def _format_plan(self, state: AgentState) -> str:
        if not state.plan:
            return "（无计划）"
        return "\n".join(f"{index}. {step}" for index, step in enumerate(state.plan, start=1))

    def _format_trajectory(self, state: ResearchState, limit: int = TRAJECTORY_LIMIT) -> str:
        items = self._current_trial_items(state)
        lines = [state.retry_context] if state.retry_context else []
        for item in items[-limit:]:
            lines.append(
                f"- trial={item.get('trial')} step={item.get('step')} "
                f"thought={_truncate(item.get('thought', ''), 160)} | "
                f"action={_truncate(item.get('action', ''), 160)} | "
                f"observation={_truncate(item.get('observation', ''))}"
            )
        return "\n".join(lines) or "（尚无执行记录）"

    @staticmethod
    def _format_memories(recalled: List[MemoryItem]) -> str:
        if not recalled:
            return "（无相关历史记忆）"
        return "\n".join(f"- [{item.memory_type}] {item.content}" for item in recalled)

    @staticmethod
    def _format_reflections(state: AgentState) -> str:
        if not state.reflections:
            return "（无）"
        return "\n".join(f"- {item}" for item in state.reflections[-2:])

    # ---------- 1) Plan ----------
    @stage
    def _plan(self, state: ResearchState, recalled: List[MemoryItem], feedback: str) -> List[str]:
        steps: List[str] = []
        if self.brain is not None:
            try:
                context = self._format_memories(recalled)
                if state.retry_context:
                    context += "\n" + state.retry_context
                if feedback:
                    if not state.retry_context:
                        context += f"\n上次反馈：{feedback}"
                    context += f"\n反思：{self._format_reflections(state)}"
                context += f"\n本轮最多 {self.max_steps_per_trial} 步，含 finish。可用工具：\n"
                context += "\n".join(f"{t.name}: {t.description}" for t in self.tools.values())
                steps = self.brain.plan(goal=state.goal, memories=context)
            except Exception as exc:  # noqa: BLE001 - 兜底优先，不让模型层打断控制流
                self._record(state, "plan", exc)

        steps = [str(step).strip() for step in steps if str(step).strip()]
        if steps:
            state.plan_source = "llm"
            state.plan = steps[:min(MAX_PLAN_STEPS, self.max_steps_per_trial)]
            logger.info("计划生成成功（LLM，%d 步）：%s", len(state.plan), state.plan)
            return state.plan

        mem_hint = f"（已参考 {len(recalled)} 条历史记忆）" if recalled else ""
        state.plan_source = "fallback"
        state.plan = ["检索相关文档", "依据原文提交答案"] if self.docs_only else [
            f"收集与目标相关的资料或上下文{mem_hint}",
            "执行核心分析或代码验证",
            "整合结论并检查是否满足目标",
        ]
        logger.info("计划使用本地兜底（%d 步）", len(state.plan))
        return state.plan

    # ---------- 2) ReAct ----------
    def _fallback_action(self, state: AgentState) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._current_trial_items(state) and "search_docs" in self.tools:
            return "search_docs", {"query": state.goal}
        return None

    @staticmethod
    def _protocol_error(calls, thought: str, force_finish: bool) -> Optional[str]:
        if not calls:
            return "没有工具调用" if thought else "模型返回空响应"
        if len(calls) != 1:
            return "一次只能调用一个工具"
        call = calls[0]
        if not isinstance(call, (list, tuple)) or len(call) != 2:
            return "工具调用格式错误"
        name, args = call
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            return "工具调用格式错误"
        if force_finish and name.strip() != "finish":
            return "提交阶段只能调用 finish"
        if name.strip() == "finish":
            answer = args.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                return EMPTY_FINISH
        return None

    @stage
    def _react_step(
        self,
        state: ResearchState,
        step_index: int,
        force_finish: bool = False,
    ) -> Tuple[str, Optional[Tuple[str, Dict[str, Any]]], str]:
        if self.brain is not None:
            try:
                thought, calls = self.brain.act(
                    goal=state.goal,
                    trial=state.trial,
                    max_trials=self.max_trials,
                    step=step_index,
                    max_steps=self.max_steps_per_trial,
                    plan=self._format_plan(state),
                    trajectory=self._format_trajectory(state),
                    reflections=self._format_reflections(state),
                    force_finish=force_finish,
                )
            except Exception as exc:  # noqa: BLE001
                self._record(state, "react", exc)
            else:
                error = self._protocol_error(calls, thought, force_finish)
                if error:
                    logger.warning("ReAct 协议错误 trial=%d step=%d %s", state.trial, step_index, error)
                    return error, None, "protocol"
                name, args = calls[0]
                logger.info("ReAct 决策（LLM）trial=%d step=%d tool=%s", state.trial, step_index, name)
                return thought.strip(), (name.strip(), args), "llm"

        # 离线和请求异常保留原有降级路径。提交阶段不能退回检索。
        action = None if force_finish else self._fallback_action(state)
        if action is None:
            return "（兜底）没有可执行的下一步动作。", None, "fallback"
        return f"（兜底）先调用 {action[0]} 获取基础信息。", action, "fallback"

    # ---------- 3) 工具执行 ----------
    @stage
    def _execute_action(
        self,
        state: ResearchState,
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

        try:
            if tool_name == "search_docs" and getattr(tool, "response_format", None) == "content_and_artifact":
                args = SearchDocsArgs.model_validate(tool_args)
                message = tool.invoke(dict(type="tool_call", name=tool_name, args=tool_args,
                                           id=f"trial-{state.trial}-step-{state.current_step_idx}"))
                docs = message.artifact or []
                fresh = state.evidence.record(args, docs, state.trial, state.current_step_idx)
                if docs and not fresh:
                    return "[Guard] 本次检索无新增文档，请依据已有证据提交：" + ", ".join(
                        doc.doc_id for doc in docs), False
                observation = "\n".join(doc.render() for doc in fresh) if fresh else message.content
            else:
                observation = tool.invoke(tool_args)
        except ValidationError as exc:
            # 参数不合法时不执行工具，把错误作为 Observation 回灌，下一轮还有机会改
            return f"[Validation] 工具参数不符合 Schema: {_truncate(exc, 200)}", False
        except Exception as exc:  # noqa: BLE001
            return f"[Tool Error - {tool_name}] {type(exc).__name__}: {exc}", False

        observation = str(observation)
        logger.info(
            "工具执行完成 tool=%s observation=%s",
            tool_name,
            _truncate(observation, 120),
        )
        return observation, False

    # ---------- 4) 单轮步骤循环 ----------
    def _run_trial_steps(self, state: ResearchState, *, submit_only: bool = False) -> None:
        seen_actions: set = set()
        correcting = False
        force_finish = submit_only

        for step_index in range(1, self.max_steps_per_trial + 1):
            state.current_step_idx = step_index
            if self.brain is not None and "finish" in self.tools and step_index == self.max_steps_per_trial:
                force_finish = True
            thought, action, source = self._react_step(state, step_index, force_finish)

            if source == "protocol":
                # 纠正占用下一步预算。连续失败后只允许提交，禁止重复执行工具。
                exhausted = force_finish or step_index == self.max_steps_per_trial
                force_finish = "finish" in self.tools and (correcting or thought == EMPTY_FINISH)
                correcting = True
                if exhausted:
                    hint = "协议纠正失败，本轮停止。"
                elif force_finish:
                    hint = "仅调用 finish 提交已有结论，注明缺口，answer 不能为空。"
                else:
                    hint = "请返回一个工具调用，证据已足够时立即调用 finish。"
                state.trajectory.append(dict(
                    trial=str(state.trial), step=str(step_index), source=source,
                    thought="", action="None", observation=f"[Protocol] {thought}。{hint}",
                ))
                if exhausted:
                    break
                continue
            correcting = False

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
            if tool_name == "search_docs":
                try:
                    cached = state.evidence.lookup(SearchDocsArgs.model_validate(tool_args))
                except ValidationError:
                    cached = []  # 交给工具层统一报告参数错误
                blocked = state.trial > 1 and bool(state.evidence.documents) and not state.missing_evidence
                if cached or blocked:
                    reason = ("已复用 " + ", ".join(cached)) if cached else "评估未指出需要补查的知识库证据"
                    force_finish = self.docs_only and not state.missing_evidence
                    state.trajectory.append(dict(
                        trial=str(state.trial), step=str(step_index), source=source,
                        thought=thought, action=signature, tool=tool_name,
                        retrieval="cache" if cached else "blocked",
                        observation=f"[Guard] {reason}，请依据已有原文继续，不要重复检索。",
                    ))
                    logger.info("检索已跳过 trial=%d step=%d %s", state.trial, step_index, reason)
                    continue
            if signature in seen_actions:
                can_submit = self.docs_only and bool(state.evidence.documents) and step_index < self.max_steps_per_trial
                state.trajectory.append(
                    {
                        "trial": str(state.trial),
                        "step": str(step_index),
                        "source": source,
                        "thought": thought,
                        "action": signature,
                        "observation": ("[Guard] 本次检索无新增文档，请提交已有结果。" if can_submit
                                        else "[Guard] 检测到重复动作，提前结束本轮以避免空转。"),
                    }
                )
                if can_submit:
                    continue
                logger.warning("检测到重复动作，提前结束 trial=%d", state.trial)
                break
            seen_actions.add(signature)

            observation, should_finish = self._execute_action(state, tool_name, tool_args)
            if tool_name == "search_docs" and observation.startswith("[Guard]"):
                force_finish = self.docs_only
                logger.info("检索无新增证据 trial=%d step=%d", state.trial, step_index)
            state.trajectory.append(
                {
                    "trial": str(state.trial),
                    "step": str(step_index),
                    "source": source,
                    "thought": thought,
                    "action": json.dumps([tool_name, tool_args], ensure_ascii=False),
                    "observation": observation,
                    "tool": tool_name,
                }
            )
            if should_finish:
                break

    # ---------- 5) Evaluate ----------
    @staticmethod
    def _observation_is_usable(observation: str) -> bool:
        blocked_prefixes = ("[Protocol", "[Error", "[Tool Error", "[Validation", "[Guard", "[Finish")
        text = observation.strip()
        if not text or text.startswith(blocked_prefixes):
            return False
        return not text.startswith(("无动作可执行", "未检索到匹配文档"))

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

    @stage
    def _evaluate(self, state: ResearchState) -> Tuple[bool, str, Optional[str]]:
        state.missing_evidence = []
        state.needs_other_tools = False
        if self.docs_only:
            if not state.evidence.documents:
                return False, "未检索到匹配文档，无法依据知识库回答。", None
            if self.brain and not state.draft_answer:
                return False, "已有检索证据，请在预算内调用 finish 提交答案。", None
        if self.brain is not None:
            try:
                result = self.brain.evaluate(
                    goal=state.goal,
                    plan=self._format_plan(state),
                    trajectory=self._format_trajectory(state, limit=10),
                    draft_answer=state.draft_answer or "（无）",
                )
            except Exception as exc:  # noqa: BLE001
                self._record(state, "evaluate", exc)
            else:
                state.missing_evidence = [gap.strip() for gap in result.missing_evidence if gap.strip()]
                state.needs_other_tools = result.needs_other_tools
                if result.passed and not state.draft_answer:
                    return False, "尚未通过 finish 提交有效草稿。", None
                passed = bool(result.passed)
                feedback = result.feedback.strip() or (
                    "模型判定通过。" if passed else "模型判定未通过，但未给出原因。"
                )
                final_answer = result.final_answer.strip() or state.draft_answer
                logger.info("评估（LLM）passed=%s feedback=%s", passed, _truncate(feedback, 160))
                return passed, feedback, final_answer

        if self.brain is not None and not state.draft_answer:
            return False, "尚未通过 finish 提交有效草稿。", None
        passed, feedback = self._fallback_evaluate(state)
        logger.info("评估使用本地兜底：passed=%s feedback=%s", passed, feedback)
        return passed, feedback, state.draft_answer

    # ---------- 6) Reflexion ----------
    @stage
    def _reflect(self, state: ResearchState, feedback: str) -> str:
        reflection = ""
        if self.brain is not None:
            try:
                result = self.brain.reflect(
                    goal=state.goal,
                    feedback=feedback,
                    trajectory=self._format_trajectory(state, limit=10),
                )
                reflection = result.reflection.strip()
            except Exception as exc:  # noqa: BLE001
                self._record(state, "reflect", exc)

        if not reflection:
            reflection = (
                f"针对目标「{state.goal}」，上次尝试未通过原因：{feedback}。"
                "下次需先验证输入边界，并在每个工具调用后检查观察是否真的推进了目标。"
            )
            logger.info("反思使用本地兜底：%s", _truncate(reflection, 200))
        else:
            logger.info("反思（LLM）：%s", _truncate(reflection, 200))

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
    def _compose_final_answer(state: AgentState, final_answer: Optional[str]) -> str:
        if final_answer and final_answer.strip():
            return final_answer.strip()
        if state.draft_answer and state.draft_answer.strip():
            return state.draft_answer.strip()
        for item in reversed(state.trajectory):
            observation = item.get("observation", "")
            if LangChainResearchAgent._observation_is_usable(observation):
                return f"已完成任务「{state.goal}」。关键观察：{observation}"
        return f"已完成任务「{state.goal}」，但没有产生可展示的观察结果。"

    def run(self, user_id: str, goal: str) -> ResearchState:
        recalled = self.memory.search(query=goal, user_id=user_id, top_k=3)
        state = ResearchState(user_id=user_id, goal=goal)
        logger.info(
            "任务开始 user_id=%s goal=%s recalled=%d brain=%s",
            user_id,
            goal,
            len(recalled),
            "on" if self.brain is not None else "off",
        )

        last_feedback = ""
        for trial in range(1, self.max_trials + 1):
            state.trial = trial
            state.draft_answer = None
            logger.info("trial %d/%d 开始", trial, self.max_trials)

            state.retry_context = state.evidence.prior_context(trial)
            submit_only = False
            if state.retry_context:
                state.retry_context += f"\n上轮反馈：{last_feedback}"
                if state.missing_evidence:
                    state.retry_context += "\n仅补查这些缺口：" + "、".join(state.missing_evidence)
                else:
                    state.retry_context += "\n无需再查知识库，复用以上原文。"
                    submit_only = not state.needs_other_tools and self.brain is not None and "finish" in self.tools
            if submit_only:
                state.plan_source = "reuse"
                state.plan = ["根据评估反馈修订答案，引用已有证据并调用 finish 提交。"]
            else:
                self._plan(state, recalled, last_feedback)
            self._run_trial_steps(state, submit_only=submit_only)

            passed, feedback, final_answer = self._evaluate(state)
            last_feedback = feedback
            if passed:
                state.final_answer = self._compose_final_answer(state, final_answer)
                state.success = True
                state.status = "SUCCESS"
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

            if trial < self.max_trials and (
                not state.evidence.documents or state.missing_evidence or state.needs_other_tools
            ):
                self._reflect(state, feedback)

        state.final_answer = (
            f"已达到最大尝试次数（{self.max_trials} 次），仍未完全通过评估。"
            f"最后一次反馈：{last_feedback}"
        )
        if state.evidence.documents:
            state.status = "PARTIAL"
            text = "\n".join(e.document.render() for e in state.evidence.documents.values())
            state.final_answer = f"部分结果（仅列召回原文，未通过评估）：\n{text}\n{state.final_answer}"
        state.success = False
        logger.warning("达到最大尝试次数，任务未通过评估")
        return state
