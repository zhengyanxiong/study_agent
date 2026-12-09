"""阶段一原生 Python 实现的离线单测：不访问网络，不依赖 pytest。"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

import httpx
from openai import APITimeoutError

from common_data import MemoryItem, Tool, ToolRegistry
from llm_relay import (
    LLMResult,
    RelayConfig,
    RelayConfigError,
    RelayLLM,
    extract_json_object,
    validate_data,
)
from personal_dev_assistent import (
    LongTermMemory,
    ResearchDebugAgent,
    build_default_registry,
    main,
    run_python_tool,
)


class FakeLLM:
    """按 purpose 返回预设 JSON，模拟中转站的成功/失败。"""

    def __init__(self, responses: Dict[str, List[Any]]) -> None:
        self.responses = {key: list(value) for key, value in responses.items()}
        self.calls: List[str] = []
        self.prompts: List[str] = []

    def generate_json(
        self,
        system_instruction: str,
        prompt: str,
        schema: Dict[str, Any],
        max_retries: Optional[int] = None,
        purpose: str = "",
    ) -> LLMResult:
        self.calls.append(purpose)
        self.prompts.append(prompt)
        queue = self.responses.get(purpose)
        if not queue:
            return LLMResult(ok=False, error=f"fake 未配置 {purpose}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, LLMResult):
            return item
        return LLMResult(ok=True, data=item, attempts=1)


def make_agent(
    llm: Optional[FakeLLM],
    registry: Optional[ToolRegistry] = None,
    memory: Optional[LongTermMemory] = None,
    max_trials: int = 2,
    max_steps: int = 4,
) -> ResearchDebugAgent:
    return ResearchDebugAgent(
        tools=registry or build_default_registry(),
        memory=memory or LongTermMemory(),
        llm=llm,
        max_trials=max_trials,
        max_steps_per_trial=max_steps,
    )


class JsonExtractionTests(unittest.TestCase):
    def test_plain_object(self) -> None:
        data, error = extract_json_object('{"ok": true, "n": 2}')
        self.assertEqual(error, "")
        self.assertEqual(data, {"ok": True, "n": 2})

    def test_markdown_fence(self) -> None:
        raw = '```json\n{"steps": ["a", "b"]}\n```'
        data, error = extract_json_object(raw)
        self.assertEqual(error, "")
        self.assertEqual(data, {"steps": ["a", "b"]})

    def test_prose_around_object(self) -> None:
        raw = '这是结果：{"passed": false, "feedback": "缺证据"} 请查收。'
        data, error = extract_json_object(raw)
        self.assertEqual(error, "")
        self.assertEqual(data, {"passed": False, "feedback": "缺证据"})

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(extract_json_object("")[0])
        self.assertIsNone(extract_json_object("not json")[0])

    def test_top_level_array_rejected(self) -> None:
        data, error = extract_json_object("[1, 2, 3]")
        self.assertIsNone(data)
        self.assertIn("JSON 对象", error)


class SchemaValidationTests(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "required": ["action"],
        "properties": {
            "action": {
                "type": "object",
                "required": ["tool", "args"],
                "properties": {
                    "tool": {"type": "string", "minLength": 1},
                    "args": {
                        "type": "object",
                        "required": ["query"],
                        "properties": {"query": {"type": "string", "minLength": 1}},
                    },
                },
            }
        },
    }

    def test_valid_nested(self) -> None:
        ok, error = validate_data(
            {"action": {"tool": "search_docs", "args": {"query": "x"}}},
            self.SCHEMA,
        )
        self.assertTrue(ok, error)

    def test_missing_nested_field_reports_path(self) -> None:
        ok, error = validate_data(
            {"action": {"tool": "search_docs", "args": {}}},
            self.SCHEMA,
        )
        self.assertFalse(ok)
        self.assertIn("$.action.args", error)
        self.assertIn("query", error)

    def test_bool_is_not_integer(self) -> None:
        ok, _ = validate_data(True, {"type": "integer"})
        self.assertFalse(ok)

    def test_empty_array_and_short_string(self) -> None:
        ok, _ = validate_data([], {"type": "array", "minItems": 1})
        self.assertFalse(ok)
        ok, _ = validate_data("", {"type": "string", "minLength": 1})
        self.assertFalse(ok)

    def test_additional_properties_false(self) -> None:
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "additionalProperties": False,
        }
        ok, error = validate_data({"a": "x", "b": 1}, schema)
        self.assertFalse(ok)
        self.assertIn("未声明字段", error)


class RelayConfigTests(unittest.TestCase):
    def test_env_fallback_and_url_trim(self) -> None:
        env = {
            "RELAY_API_KEY": "test-key",
            "RELAY_BASE_URL": "https://relay.example/v1/",
        }
        with patch.dict(os.environ, env, clear=True):
            config = RelayConfig().resolve()
        self.assertEqual(config.api_key, "test-key")
        self.assertEqual(config.base_url, "https://relay.example/v1")
        self.assertEqual(config.model, "deepseek-v4-flash")

    def test_missing_key_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RelayConfigError):
                RelayConfig().resolve()

    def test_invalid_timeout_raises(self) -> None:
        with patch.dict(os.environ, {"RELAY_API_KEY": "k"}, clear=True):
            with self.assertRaises(RelayConfigError):
                RelayConfig(timeout=0).resolve()


class RelayClientBehaviourTests(unittest.TestCase):
    def _client(self, **overrides: Any) -> RelayLLM:
        config = RelayConfig(
            api_key="test-key",
            base_url="http://relay.invalid/v1",
            model="fake-model",
            timeout=1.0,
            max_transport_retries=1,
            max_validation_retries=1,
            use_json_object_mode=False,
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return RelayLLM(config=config)

    def test_transport_retry_then_success(self) -> None:
        client = self._client()
        timeout_error = APITimeoutError(request=httpx.Request("POST", "http://relay.invalid"))
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'), finish_reason="stop")],
            usage=SimpleNamespace(completion_tokens=3),
        )
        fake_completions = SimpleNamespace(create=Mock(side_effect=[timeout_error, response]))
        client.client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

        with patch("llm_relay.time.sleep") as sleep:
            content, finish_reason = client._call_chat("system", "prompt", purpose="test")

        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(finish_reason, "stop")
        self.assertEqual(fake_completions.create.call_count, 2)
        sleep.assert_called_once()

    def test_length_truncation_is_reported_and_retried(self) -> None:
        client = self._client()
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}

        with patch.object(client, "_call_chat", return_value=("", "length")) as mocked:
            result = client.generate_json("system", "prompt", schema, purpose="truncated")

        self.assertFalse(result.ok)
        self.assertIn("截断", result.error)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(mocked.call_count, 2)
        second_prompt = mocked.call_args_list[1].kwargs["prompt"]
        self.assertIn("截断", second_prompt)
        self.assertIn("精简", second_prompt)

    def test_invalid_json_then_valid_retry(self) -> None:
        client = self._client()
        schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}

        with patch.object(
            client,
            "_call_chat",
            side_effect=[('{"a": ', "stop"), ('{"a": 1}', "stop")],
        ) as mocked:
            result = client.generate_json("system", "prompt", schema, purpose="retry")

        self.assertTrue(result.ok)
        self.assertEqual(result.data, {"a": 1})
        self.assertEqual(result.attempts, 2)
        self.assertIn("未通过本地校验", mocked.call_args_list[1].kwargs["prompt"])


class AgentControlFlowTests(unittest.TestCase):
    def test_llm_happy_path_and_fact_memory(self) -> None:
        llm = FakeLLM(
            {
                "plan": [{"steps": ["调用 run_python 计算", "汇总答案"]}],
                "react": [
                    {
                        "thought": "需要实际计算",
                        "action": {
                            "tool": "run_python",
                            "args": {"code": "result = sum(i*i for i in range(1, 101))"},
                        },
                    },
                    {
                        "thought": "已有结果",
                        "action": {"tool": "finish", "args": {"answer": "338350"}},
                    },
                ],
                "evaluate": [
                    {
                        "passed": True,
                        "feedback": "结果正确",
                        "final_answer": "1 到 100 的平方和为 338350。",
                    }
                ],
            }
        )
        memory = LongTermMemory()
        agent = make_agent(llm, memory=memory, max_steps=3)
        state = agent.run("u1", "计算平方和")

        self.assertTrue(state.success)
        self.assertEqual(state.plan_source, "llm")
        self.assertEqual(state.plan, ["调用 run_python 计算", "汇总答案"])
        self.assertEqual(state.final_answer, "1 到 100 的平方和为 338350。")
        self.assertEqual([item["source"] for item in state.trajectory], ["llm", "llm"])
        self.assertIn("338350", state.trajectory[0]["observation"])
        self.assertEqual(state.llm_errors, [])
        facts = [item for item in memory.search("338350", "u1", top_k=5) if item.memory_type == "fact"]
        self.assertEqual(len(facts), 1)

    def test_invalid_tool_args_rejected_without_execution(self) -> None:
        calls: List[Dict[str, Any]] = []

        def search(args: Dict[str, Any]) -> str:
            calls.append(args)
            return "should not run"

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="search_docs",
                description="search",
                parameters={
                    "type": "object",
                    "required": ["query"],
                    "properties": {"query": {"type": "string"}},
                },
                func=search,
            )
        )
        llm = FakeLLM(
            {
                "plan": [{"steps": ["检索"]}],
                "react": [
                    {"thought": "参数忘了", "action": {"tool": "search_docs", "args": {}}}
                ],
                "evaluate": [{"passed": False, "feedback": "缺少证据"}],
                "reflect": [{"reflection": "下次补 query 参数"}],
            }
        )
        state = make_agent(llm, registry=registry, max_trials=1, max_steps=1).run(
            "u1", "测试参数校验"
        )

        self.assertFalse(state.success)
        self.assertEqual(calls, [])
        self.assertIn("[Validation]", state.trajectory[0]["observation"])
        self.assertIn("query", state.trajectory[0]["observation"])
        self.assertEqual(len(state.reflections), 1)
        self.assertIn("最大尝试次数", state.final_answer)

    def test_unknown_tool_becomes_observation(self) -> None:
        llm = FakeLLM(
            {
                "plan": [{"steps": ["调用不存在的工具"]}],
                "react": [{"thought": "try", "action": {"tool": "missing_tool", "args": {}}}],
                "evaluate": [{"passed": False, "feedback": "工具失败"}],
                "reflect": [{"reflection": "改用可用工具"}],
            }
        )
        state = make_agent(llm, max_trials=1, max_steps=1).run("u1", "未知工具")
        self.assertIn("[Error] 未找到工具", state.trajectory[0]["observation"])
        self.assertFalse(state.success)

    def test_duplicate_action_guard_prevents_spin(self) -> None:
        calls: List[Dict[str, Any]] = []

        def search(args: Dict[str, Any]) -> str:
            calls.append(args)
            return "[Docs] ok"

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="search_docs",
                description="search",
                parameters={
                    "type": "object",
                    "required": ["query"],
                    "properties": {"query": {"type": "string"}},
                },
                func=search,
            )
        )
        action = {"thought": "same", "action": {"tool": "search_docs", "args": {"query": "q"}}}
        llm = FakeLLM(
            {
                "plan": [{"steps": ["检索"]}],
                "react": [action, action, action],
                "evaluate": [{"passed": True, "feedback": "ok", "final_answer": "done"}],
            }
        )
        state = make_agent(llm, registry=registry, max_steps=3).run("u1", "重复动作")

        self.assertEqual(len(calls), 1)
        self.assertTrue(any("[Guard]" in item["observation"] for item in state.trajectory))
        self.assertTrue(state.success)

    def test_max_trials_terminates_with_reflections(self) -> None:
        llm = FakeLLM(
            {
                "plan": [{"steps": ["尝试"]}],
                "react": [
                    {"thought": "end", "action": {"tool": "finish", "args": {"answer": "draft"}}}
                ],
                "evaluate": [{"passed": False, "feedback": "证据不足"}],
                "reflect": [{"reflection": "补充证据"}],
            }
        )
        state = make_agent(llm, max_trials=2, max_steps=1).run("u1", "一直失败")

        self.assertFalse(state.success)
        self.assertEqual(state.trial, 2)
        self.assertEqual(len(state.reflections), 2)
        self.assertIn("最大尝试次数（2 次）", state.final_answer)
        self.assertEqual(len(state.trajectory), 2)

    def test_llm_failure_falls_back_to_local_flow(self) -> None:
        llm = FakeLLM(
            {
                "plan": [LLMResult(ok=False, error="plan down")],
                "react": [LLMResult(ok=False, error="react down")],
                "evaluate": [LLMResult(ok=False, error="evaluate down")],
            }
        )
        state = make_agent(llm, max_trials=1, max_steps=2).run("u1", "LLM 全部失败")

        self.assertTrue(state.success)
        self.assertEqual(state.plan_source, "fallback")
        self.assertEqual(state.trajectory[0]["source"], "fallback")
        self.assertGreaterEqual(len(state.llm_errors), 3)
        self.assertIn("[Docs Result]", state.final_answer)

    def test_offline_mode_without_llm(self) -> None:
        state = make_agent(None, max_trials=1, max_steps=2).run("u1", "离线兜底")
        self.assertTrue(state.success)
        self.assertEqual(state.plan_source, "fallback")
        self.assertEqual(state.llm_errors, [])
        self.assertIn("[Docs Result]", state.final_answer)

    def test_evaluate_uses_finish_draft(self) -> None:
        llm = FakeLLM(
            {
                "plan": [{"steps": ["直接回答"]}],
                "react": [
                    {"thought": "known", "action": {"tool": "finish", "args": {"answer": "42"}}}
                ],
                "evaluate": [{"passed": True, "feedback": "ok"}],
            }
        )
        state = make_agent(llm, max_steps=1).run("u1", "答案是什么")
        self.assertTrue(state.success)
        self.assertEqual(state.final_answer, "42")


class ToolTests(unittest.TestCase):
    def test_run_python_exec_namespace_supports_top_level_helpers(self) -> None:
        # 回归：exec 的 globals/locals 分开时，推导式看不到顶层 def，会报 NameError
        code = (
            "def total(xs):\n"
            "    return sum(xs)\n\n"
            "values = [1, 2, 3]\n"
            "result = sum(total([n]) for n in values)\n"
        )
        output = run_python_tool({"code": code})
        self.assertEqual(output, "[Python Output] 6")

    def test_run_python_captures_stdout(self) -> None:
        leaked = io.StringIO()
        with contextlib.redirect_stdout(leaked):
            output = run_python_tool({"code": "print('hello from tool')\nresult = 1"})
        self.assertEqual(leaked.getvalue(), "")
        self.assertIn("[Python Output] 1", output)
        self.assertIn("hello from tool", output)

    def test_tool_exception_is_observation(self) -> None:
        registry = build_default_registry()
        tool = registry.get("run_python")
        self.assertIsNotNone(tool)
        output = tool.run({"code": "raise ValueError('boom')"})
        self.assertIn("[Tool Error - run_python]", output)
        self.assertIn("ValueError", output)


class MemoryTests(unittest.TestCase):
    def test_search_filters_by_user(self) -> None:
        memory = LongTermMemory()
        memory.add(MemoryItem(content="Python 偏好简洁", memory_type="preference", user_id="u1"))
        memory.add(MemoryItem(content="Python 其他用户", memory_type="preference", user_id="u2"))
        results = memory.search("Python", "u1", top_k=5)
        self.assertEqual([item.user_id for item in results], ["u1"])


class CliTests(unittest.TestCase):
    def test_offline_json_output_is_parseable(self) -> None:
        import json

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = main(["--offline", "--json", "离线 CLI 冒烟"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["success"])
        self.assertEqual(payload["plan_source"], "fallback")
        self.assertTrue(payload["trajectory"])
        self.assertIn("--offline", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
