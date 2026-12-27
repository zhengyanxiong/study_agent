"""阶段二 LangChain 版的离线单测：不访问网络，不依赖 pytest。

跑法（需要 langchain 环境）：
    .venv/bin/python -m unittest discover -s lc_agent/tests -t .
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from pydantic import ValidationError

from common_data import MemoryItem
from lc_agent.agent import LangChainResearchAgent
from lc_agent.brain import LangChainBrain
from lc_agent.cli import main
from lc_agent.config import LangChainConfig, LangChainConfigError
from lc_agent.memory import LongTermMemory
from lc_agent.schemas import Evaluation, Reflection
from lc_agent.tools import build_tools, run_python
from llama_agent import llama


class FakeBrain:
    """按顺序返回预设结果，模拟 LangChainBrain 的四个决策点。"""

    def __init__(
        self,
        *,
        plan_steps: Any = None,
        actions: Optional[List[Any]] = None,
        evaluations: Optional[List[Any]] = None,
        reflections: Optional[List[Any]] = None,
    ) -> None:
        self.plan_steps = plan_steps if plan_steps is not None else ["先用 run_python 算，再核对"]
        self.actions = list(actions) if actions else [
            ("先算一遍", [["run_python", {"code": "result = 338350"}]])
        ]
        self.evaluations = list(evaluations) if evaluations else [
            Evaluation(passed=True, feedback="通过", final_answer="338350")
        ]
        self.reflections = list(reflections) if reflections else [
            Reflection(reflection="下一轮先跑通代码再结束")
        ]
        self.plan_calls = 0
        self.act_calls = 0
        self.evaluate_calls = 0
        self.reflect_calls = 0
        self.last_act_kwargs: Dict[str, Any] = {}

    @staticmethod
    def _take(queue: List[Any]) -> Any:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    def plan(self, *, goal: str, memories: str) -> List[str]:
        self.plan_calls += 1
        if isinstance(self.plan_steps, Exception):
            raise self.plan_steps
        return list(self.plan_steps)

    def act(self, **kwargs: Any) -> Tuple[str, List[List[Any]]]:
        self.act_calls += 1
        self.last_act_kwargs = kwargs
        return self._take(self.actions)

    def evaluate(self, **kwargs: Any) -> Evaluation:
        self.evaluate_calls += 1
        return self._take(self.evaluations)

    def reflect(self, **kwargs: Any) -> Reflection:
        self.reflect_calls += 1
        return self._take(self.reflections)


def make_agent(
    brain: Optional[FakeBrain],
    memory: Optional[LongTermMemory] = None,
    max_trials: int = 2,
    max_steps: int = 3,
) -> LangChainResearchAgent:
    return LangChainResearchAgent(
        tools=build_tools(offline=True),
        memory=memory if memory is not None else LongTermMemory(),
        brain=brain,
        max_trials=max_trials,
        max_steps_per_trial=max_steps,
    )


class ToolTests(unittest.TestCase):
    def test_search_logs(self) -> None:
        llama._get_index.cache_clear()
        self.addCleanup(llama._get_index.cache_clear)
        with self.assertLogs(llama.logger, level="INFO") as logs:
            llama.search_docs("重复消费", module="queue", offline=True)
            llama.search_docs("幂等", offline=True)
            llama.search_docs("INC-999", offline=True)
            with patch.object(llama, "VectorStoreIndex", side_effect=RuntimeError("private")):
                llama._get_index.cache_clear()
                llama.search_docs("重复消费", offline=True)
        trace = "\n".join(logs.output)
        for event in (
            "index.build.complete", "cache=miss", "cache=hit", "search.hit rank=1",
            "search.complete matches=0", "search.failed stage=index error=RuntimeError",
        ):
            self.assertIn(event, trace)
        self.assertNotIn("重复消费", trace)
        self.assertNotIn("private", trace)

    def test_offline_index_is_lazy_and_reused(self) -> None:
        llama._get_index.cache_clear()
        self.addCleanup(llama._get_index.cache_clear)
        with patch("llama_agent.llama.OpenAIEmbedding") as remote:
            tool = {t.name: t for t in build_tools(offline=True)}["search_docs"]
            self.assertEqual(llama._get_index.cache_info().currsize, 0)
            args = {"query": "上下文", "module": "memory"}
            self.assertEqual(len(tool.invoke(args).splitlines()), 2)
            self.assertNotIn("INC-305", tool.invoke({**args, "doc_type": "spec"}))
            self.assertEqual(llama._get_index.cache_info().hits, 1)
            remote.assert_not_called()

    def test_run_python_returns_result(self) -> None:
        self.assertIn("338350", run_python("result = sum(i*i for i in range(1, 101))"))

    def test_run_python_captures_stdout(self) -> None:
        output = run_python("print('hi')\nresult = 1")
        self.assertIn("stdout:\nhi", output)
        self.assertIn("[Python Output] 1", output)

    def test_search_docs_by_topic_and_type(self) -> None:
        tool = {t.name: t for t in build_tools(offline=True)}["search_docs"]
        for module, query, incident, spec_query in [
            ("queue", "重复消费", "INC-204", "任务队列"),
            ("memory", "上下文溢出", "INC-305", "上下文窗口"),
            ("retrieval", "向量维度", "INC-406", "向量检索"),
        ]:
            with self.subTest(module=module):
                self.assertIn(incident, tool.invoke({"query": query}).splitlines()[0])
                args = {"query": query, "module": module}
                result = tool.invoke({**args, "doc_type": "postmortem"})
                self.assertIn(incident, result)
                self.assertEqual(len(result.splitlines()), 1)
                spec = tool.invoke({"query": spec_query, "module": module, "doc_type": "spec"})
                self.assertIn(spec_query, spec)
                self.assertIn(module, spec)
                self.assertNotIn("INC-", spec)
        self.assertIn("未检索到", tool.invoke({"query": "INC-999"}))
        self.assertIn("未检索到", tool.invoke({"query": "INC-204", "module": "memory"}))
        self.assertEqual(len(tool.invoke({"query": "INC-204"}).splitlines()), 1)
        with self.assertRaises(ValidationError):
            tool.invoke({"query": "故障", "module": "unknown"})
        with self.assertRaises(ValidationError):
            tool.invoke({"query": ""})

    def test_schema_is_generated_from_pydantic(self) -> None:
        tools = {tool.name: tool for tool in build_tools()}
        self.assertEqual(set(tools), {"run_python", "search_docs", "finish"})
        schema = tools["run_python"].args_schema.model_json_schema()
        self.assertEqual(schema["required"], ["code"])
        self.assertIn("code", schema["properties"])

    def test_invalid_args_raise_validation_error(self) -> None:
        tool = {tool.name: tool for tool in build_tools()}["run_python"]
        with self.assertRaises(ValidationError):
            tool.invoke({})


class ConfigTests(unittest.TestCase):
    def test_env_fallback_and_url_trim(self) -> None:
        env = {
            "RELAY_API_KEY": "k-1",
            "RELAY_BASE_URL": "https://relay.example.com/",
            "RELAY_MODEL": "deepseek-v4-flash",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = LangChainConfig().resolve()
        self.assertEqual(cfg.api_key, "k-1")
        self.assertEqual(cfg.base_url, "https://relay.example.com")
        self.assertEqual(cfg.model, "deepseek-v4-flash")

    def test_missing_key_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LangChainConfigError):
                LangChainConfig().resolve()

    def test_invalid_timeout_raises(self) -> None:
        with patch.dict(os.environ, {"RELAY_API_KEY": "k"}, clear=True):
            with self.assertRaises(LangChainConfigError):
                LangChainConfig(timeout=0).resolve()


class MemoryTests(unittest.TestCase):
    def test_search_filters_by_user(self) -> None:
        memory = LongTermMemory()
        memory.add(MemoryItem(content="A 的方案", memory_type="fact", user_id="u_a"))
        memory.add(MemoryItem(content="B 的方案", memory_type="fact", user_id="u_b"))
        hits = memory.search(query="方案", user_id="u_a", top_k=5)
        self.assertEqual([item.content for item in hits], ["A 的方案"])


class AgentLoopTests(unittest.TestCase):
    def test_search_evidence_reaches_agent(self) -> None:
        args = {"query": "重复消费", "module": "queue", "doc_type": "postmortem"}
        brain = FakeBrain(actions=[("查复盘", [["search_docs", args]]), ("提交", [["finish", {"answer": "INC-204"}]])])
        state = make_agent(brain, max_steps=2).run(user_id="u_001", goal="排查重复消费")
        self.assertIn("INC-204", state.trajectory[0]["observation"])
        self.assertIn("幂等", state.trajectory[0]["observation"])

    def test_happy_path(self) -> None:
        brain = FakeBrain(
            actions=[
                ("先算一遍", [["run_python", {"code": "result = 338350"}]]),
                ("数值有了，交答案", [["finish", {"answer": "338350"}]]),
            ],
            evaluations=[Evaluation(passed=True, feedback="通过", final_answer="338350")],
        )
        state = make_agent(brain).run(user_id="u_001", goal="算平方和")

        self.assertTrue(state.success)
        self.assertEqual(state.trial, 1)
        self.assertEqual(state.plan_source, "llm")
        self.assertEqual(state.plan, ["先用 run_python 算，再核对"])
        self.assertEqual(state.final_answer, "338350")
        self.assertEqual([item["source"] for item in state.trajectory], ["llm", "llm"])
        self.assertTrue(state.trajectory[0]["observation"].startswith("[Python Output]"))

    def test_success_writes_fact_memory(self) -> None:
        memory = LongTermMemory()
        brain = FakeBrain(
            actions=[("交答案", [["finish", {"answer": "338350"}]])],
            evaluations=[Evaluation(passed=True, feedback="通过", final_answer="338350")],
        )
        make_agent(brain, memory=memory).run(user_id="u_001", goal="算平方和")
        contents = [item.content for item in memory.search("平方和", "u_001", top_k=5)]
        self.assertIn("338350", contents)

    def test_invalid_tool_args_become_observation(self) -> None:
        brain = FakeBrain(actions=[("参数没写全", [["run_python", {}]])])
        state = make_agent(brain).run(user_id="u_001", goal="算平方和")

        self.assertTrue(state.trajectory[0]["observation"].startswith("[Validation]"))
        self.assertFalse(state.llm_errors)

    def test_unknown_tool_becomes_observation(self) -> None:
        brain = FakeBrain(actions=[("乱调", [["read_file", {"path": "a.txt"}]])])
        state = make_agent(brain).run(user_id="u_001", goal="算平方和")

        self.assertIn("未找到工具: read_file", state.trajectory[0]["observation"])

    def test_duplicate_action_guard(self) -> None:
        brain = FakeBrain(actions=[("搜一下", [["search_docs", {"query": "平方和"}]])])
        state = make_agent(brain, max_steps=3).run(user_id="u_001", goal="算平方和")

        observations = [item["observation"] for item in state.trajectory]
        self.assertTrue(any(obs.startswith("[Guard]") for obs in observations))

    def test_plan_falls_back_when_brain_raises(self) -> None:
        brain = FakeBrain(
            plan_steps=RuntimeError("relay down"),
            actions=[("交答案", [["finish", {"answer": "兜底答案"}]])],
        )
        state = make_agent(brain).run(user_id="u_001", goal="算平方和")

        self.assertEqual(state.plan_source, "fallback")
        self.assertEqual(len(state.plan), 3)
        self.assertTrue(state.llm_errors[0].startswith("plan: RuntimeError"))

    def test_act_error_falls_back_to_search(self) -> None:
        brain = FakeBrain(actions=[RuntimeError("timeout")])
        state = make_agent(brain).run(user_id="u_001", goal="给仓库补 README")

        self.assertEqual(state.trajectory[0]["source"], "fallback")
        self.assertIn("search_docs", state.trajectory[0]["action"])
        self.assertTrue(state.llm_errors[0].startswith("react: RuntimeError"))

    def test_evaluate_error_falls_back_to_rules(self) -> None:
        brain = FakeBrain(
            actions=[("交答案", [["finish", {"answer": "42"}]])],
            evaluations=[RuntimeError("judge down")],
        )
        state = make_agent(brain).run(user_id="u_001", goal="算个答案")

        self.assertTrue(state.success)
        self.assertEqual(state.final_answer, "42")
        self.assertTrue(any(error.startswith("evaluate:") for error in state.llm_errors))

    def test_finish_without_answer_is_not_success(self) -> None:
        brain = FakeBrain(
            actions=[("收尾", [["finish", {"answer": ""}]])],
            evaluations=[Evaluation(passed=False, feedback="没有给出任何数值")],
        )
        state = make_agent(brain, max_trials=2).run(user_id="u_001", goal="算平方和")

        self.assertFalse(state.success)
        self.assertEqual(len(state.reflections), 1)
        self.assertIn("最大尝试次数", state.final_answer)

    def test_max_trials_stops_and_keeps_last_feedback(self) -> None:
        brain = FakeBrain(
            actions=[("交答案", [["finish", {"answer": ""}]])],
            evaluations=[Evaluation(passed=False, feedback="还是没答案")],
        )
        state = make_agent(brain, max_trials=2).run(user_id="u_001", goal="算平方和")

        self.assertFalse(state.success)
        self.assertEqual(brain.evaluate_calls, 2)
        self.assertEqual(brain.reflect_calls, 1)
        self.assertIn("还是没答案", state.final_answer)

    def test_offline_without_brain(self) -> None:
        state = make_agent(None).run(user_id="u_001", goal="给这个仓库补一份 README")

        self.assertTrue(state.success)
        self.assertEqual(state.plan_source, "fallback")
        self.assertEqual(state.trajectory[0]["source"], "fallback")
        self.assertFalse(state.llm_errors)

    def test_protocol_correction_preserves_evidence_without_new_trial(self):
        for invalid in [("继续查", []), ("", []), ("格式不对", [["只有名字"]]),
                        ("提交", [["finish", {"answer": "  "}]]), ("", [["finish", {"answer": None}]])]:
            with self.subTest(invalid=invalid):
                brain = FakeBrain(actions=[
                    ("查", [["search_docs", {"query": "INC-204"}]]),
                    invalid,
                    ("提交", [["finish", {"answer": "INC-204"}]]),
                ])
                state = make_agent(brain, max_steps=4).run("u", "查复盘")
                self.assertTrue(state.success)
                self.assertEqual(state.trial, 1)
                self.assertEqual([t["source"] for t in state.trajectory], ["llm", "protocol", "llm"])
                self.assertIn("INC-204", brain.last_act_kwargs["trajectory"])
                self.assertIn("[Protocol]", brain.last_act_kwargs["trajectory"])
                self.assertFalse(state.llm_errors)

    def test_protocol_retries_bounded_and_wrong_tool_not_executed(self):
        brain = FakeBrain(actions=[("", []), ("", []), ("再查", [["search_docs", {"query": "INC-204"}]])])
        state = make_agent(brain, max_trials=1, max_steps=6).run("u", "查复盘")
        self.assertEqual(brain.act_calls, 3)
        self.assertTrue(brain.last_act_kwargs["force_finish"])
        self.assertFalse(state.success)
        self.assertTrue(all(t["source"] == "protocol" for t in state.trajectory))

    def test_last_step_requires_finish_even_with_all_tools(self):
        brain = FakeBrain(actions=[("查询", [["search_docs", {"query": "INC-204"}]])])
        state = make_agent(brain, max_trials=1, max_steps=1).run("u", "查复盘")
        self.assertTrue(brain.last_act_kwargs["force_finish"])
        self.assertFalse(state.success)
        self.assertEqual(state.trajectory[0]["source"], "protocol")

    def test_prompt_payload_contains_plan_and_trajectory(self) -> None:
        brain = FakeBrain(
            actions=[
                ("先算", [["run_python", {"code": "result = 1"}]]),
                ("交答案", [["finish", {"answer": "1"}]]),
            ]
        )
        make_agent(brain).run(user_id="u_001", goal="算平方和")

        self.assertIn("1. 先用 run_python 算，再核对", brain.last_act_kwargs["plan"])
        self.assertIn("trial=1 step=1", brain.last_act_kwargs["trajectory"])


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tools = build_tools(offline=True, docs_only=True)
        self.assertEqual({t.name for t in self.tools}, {"search_docs", "finish"})

    def test_exact_lookup_bypasses_embeddings(self):
        with patch.object(llama, "_get_index") as index:
            result = llama.search_docs("请查 inc-204 的处理方案")
            self.assertIn("发送 ACK 前退出", result)
            self.assertNotIn("INC-305", result)
            self.assertIn("未检索到", llama.search_docs("INC-204", doc_type="spec"))
            self.assertIn("未检索到", llama.search_docs("INC-999"))
            index.assert_not_called()

    def test_finish_only_after_duplicate_or_at_budget(self):
        brain = LangChainBrain(LangChainConfig(api_key="offline-test"), tools=self.tools)
        self.assertIsNotNone(brain.finish_chain)
        with patch.object(brain, "finish_chain") as finish, patch.object(brain, "action_chain") as normal:
            for step, trace in [(1, ""), (2, "[Guard] 本次检索无新增文档"), (4, "已有结果")]:
                brain.act(goal="复盘", trial=1, max_trials=2, step=step, max_steps=4,
                          plan="检索", trajectory=trace, reflections="")
            self.assertEqual(finish.invoke.call_count, 2)
            self.assertEqual(normal.invoke.call_count, 1)

    def test_no_hits_cannot_pass(self):
        agent = LangChainResearchAgent(self.tools, LongTermMemory(), max_trials=1)
        state = agent.run("u", "INC-999")
        self.assertEqual(state.status, "FAILED")
        self.assertFalse(state.success)

    def test_replan_and_partial(self):
        brain = FakeBrain(actions=[
            ("查", [["search_docs", {"query": "INC-204"}]]),
            ("换词", [["search_docs", {"query": "INC-204 原因"}]]),
            ("提交", [["finish", {"answer": "无依据的结论"}]]),
        ], evaluations=[Evaluation(passed=False, feedback="缺少修复依据", missing_evidence=["修复依据"])],
            reflections=[Reflection(reflection="引用原文")])
        agent = LangChainResearchAgent(self.tools, LongTermMemory(), brain)
        with patch.object(brain, "plan", wraps=brain.plan) as planner:
            state = agent.run("u", "查复盘")
        self.assertEqual(state.status, "PARTIAL")
        self.assertFalse(state.success)
        self.assertEqual(state.trajectory[1]["retrieval"], "cache")
        self.assertIn("缺少修复依据", planner.call_args.kwargs["memories"])
        self.assertIn("引用原文", planner.call_args.kwargs["memories"])
        self.assertNotIn("run_python", planner.call_args.kwargs["memories"])
        self.assertIn("INC-204", state.final_answer)
        self.assertNotIn("无依据的结论", state.final_answer)


class CliTests(unittest.TestCase):
    def test_offline_json_output_is_parseable(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["给这个仓库补一份 README", "--offline", "--json"])

        payload = json.loads(buffer.getvalue())
        self.assertEqual(code, 0)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["plan_source"], "fallback")
        self.assertEqual(payload["trajectory"][0]["source"], "fallback")

    def test_json_contains_state_fields(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(["--offline", "--json"])

        payload = json.loads(buffer.getvalue())
        for key in ("user_id", "goal", "plan", "trajectory", "reflections", "final_answer", "success"):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
