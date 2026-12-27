import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from lc_agent.cli import main
from llama_agent.llama import _get_index
from model_trace import ModelClient, recording


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("model_trace.RUNS", self.root))
        self.enterContext(patch("lc_agent.cli._load_dotenv_safely"))
        self.enterContext(patch.dict(os.environ, {
            "RELAY_API_KEY": "fake-secret-token",
            "RELAY_BASE_URL": "https://example.invalid/v1",
            "EMBEDDING_API_KEY": "fake-secret-token",
            "EMBEDDING_BASE_URL": "https://example.invalid/v1",
        }, clear=True))
        _get_index.cache_clear()
        self.addCleanup(_get_index.cache_clear)

    def test_complete_chat_and_embedding_io(self):
        answer = "INC-204 " + "正文" * 1500
        messages = iter([
            {"content": '{"steps":["查编号","提交"]}'},
            self.tool_call("search_docs", {"query": "INC-204"}),
            self.tool_call("finish", {"answer": "不完整"}),
            {"content": '{"passed":false,"feedback":"缺原因","missing_evidence":["缺原因"],"final_answer":""}'},
            {"content": '{"reflection":"补充原因","next_action":"检索"}'},
            {"content": '{"steps":["检索","提交"]}'},
            self.tool_call("search_docs", {"query": "重复消费", "module": "queue", "doc_type": "postmortem"}),
            self.tool_call("finish", {"answer": answer}),
            {"content": json.dumps(dict(passed=True, feedback="通过", final_answer=answer))},
        ])

        def respond(request):
            payload = json.loads(request.content)
            if request.url.path.endswith("/embeddings"):
                vectors = [dict(index=i, embedding=[0.2, 0.8], object="embedding")
                           for i, _ in enumerate(payload["input"])]
                return httpx.Response(200, json=dict(data=vectors, model="test", object="list",
                                                     usage=dict(prompt_tokens=1, total_tokens=1)))
            msg = next(messages)
            reason = "tool_calls" if "tool_calls" in msg else "stop"
            return httpx.Response(200, json=dict(
                id="demo", created=1, model="test", object="chat.completion",
                choices=[dict(index=0, message=dict(role="assistant", **msg), finish_reason=reason)]))

        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond), redirect_stdout(io.StringIO()):
            code = main(["测试", "--docs-only", "--trace", "--json"])
        raw = next(self.root.glob("*/single.json")).read_text()
        trace = json.loads(raw)
        self.assertEqual(code, 0, trace["state"]["llm_errors"])
        self.assertNotIn("fake-secret-token", raw)
        first = [c for c in trace["calls"] if c["trial"] == 1]
        self.assertEqual([c["stage"] for c in first], ["plan", "react_step", "react_step", "evaluate", "reflect"])
        calls = [c for c in trace["calls"] if c["trial"] == 2]
        self.assertIn("补充原因", calls[0]["input"]["messages"][-1]["content"])
        self.assertEqual([c["stage"] for c in calls],
                         ["plan", "react_step", "execute_action", "execute_action", "react_step", "evaluate"])
        self.assertEqual(calls[2]["output"]["data"][0]["embedding"], [0.2, 0.8])
        self.assertEqual(calls[3]["input"]["input"], ["重复消费"])
        self.assertEqual(calls[4]["step"], 2)
        self.assertEqual(answer, json.loads(calls[5]["output"]["choices"][0]["message"]["content"])["final_answer"])
        self.assertIn(answer, calls[5]["input"]["messages"][-1]["content"])
        self.assertIn("tools", calls[1]["input"])

    @staticmethod
    def tool_call(name, args):
        fn = dict(name=name, arguments=json.dumps(args, ensure_ascii=False))
        return dict(content="", tool_calls=[dict(id="x", type="function", function=fn)])

    def test_transport_failure_and_retry(self):
        path = self.root / "attempts.json"
        responses = iter([httpx.ConnectError("failed"), httpx.Response(200, text="bad JSON")])

        def respond(request):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        with recording(path, {"calls": []}), ModelClient("chat", transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(httpx.ConnectError):
                client.post("https://example.invalid", json={"model": "test"})
            client.post("https://example.invalid", json={"model": "test"})
        calls = json.loads(path.read_text())["calls"]
        self.assertEqual(calls[0]["error"], "ConnectError")
        self.assertEqual(calls[1]["output"], "bad JSON")

    def test_batch_continues_after_failed_check(self):
        cases = Path(__file__).parents[1] / "cases.json"
        with patch("lc_agent.cli.load_cases") as load, redirect_stdout(io.StringIO()):
            from lc_agent.cases import load_cases
            load.return_value = load_cases(cases)
            load.return_value[0].contains.append("故意不匹配")
            self.assertEqual(main(["--cases", str(cases), "--docs-only", "--offline"]), 1)
        results = json.loads(next(self.root.glob("*/summary.json")).read_text())
        self.assertEqual([r["passed"] for r in results], [False, True, True, True])

    def test_cache_weighted_by_reported_chat_tokens(self):
        from lc_agent.cases import cache_stats

        def chat(tokens, **usage):
            return dict(kind="chat", output=dict(usage=dict(prompt_tokens=tokens, **usage)))

        calls = [
            chat(100, prompt_tokens_details={"cached_tokens": 0}),
            chat(900, prompt_cache_hit_tokens=500),
            chat(300), chat(10, prompt_cache_hit_tokens=11),
            dict(kind="chat", output="bad JSON"), dict(kind="chat", error="ReadTimeout"),
            dict(kind="embedding", output=dict(usage=dict(prompt_tokens=20, prompt_cache_hit_tokens=10))),
        ]
        self.assertEqual(cache_stats(calls), dict(requests=6, measured=2, prompt_tokens=1000,
                                                cached_tokens=500, uncached_tokens=500, hit_rate=0.5))
        self.assertIsNone(cache_stats(calls[2:])["hit_rate"])
        self.assertIsNone(cache_stats([])["hit_rate"])

    def test_react_preserves_prefix_through_previous_observations(self):
        from lc_agent.prompts import ACT_PROMPT

        def render(step, history):
            messages = ACT_PROMPT.format_messages(
                goal="查复盘", plan="查看规范和故障", reflections="先看规范",
                trial=1, max_trials=2, step=step, max_steps=4, trajectory=history,
            )
            return messages[-1].content

        previous = render(2, "规范记录")
        current = render(3, "规范记录\n复盘记录")
        prefix = previous[:previous.index("规范记录") + len("规范记录")]
        self.assertIn("查看规范和故障", prefix)
        self.assertIn("先看规范", prefix)
        self.assertTrue(current.startswith(prefix))
        self.assertIn("3/4", current)

    def test_protocol_recovery_keeps_tools_and_forces_last_step(self):
        messages = iter([
            {"content": '{"steps":["查复盘","提交"]}'},
            self.tool_call("search_docs", {"query": "INC-204"}),
            {"content": "准备提交"},
            self.tool_call("finish", {"answer": "INC-204"}),
            {"content": '{"passed":true,"feedback":"通过","final_answer":"INC-204"}'},
        ])

        def respond(request):
            msg = next(messages)
            reason = "tool_calls" if "tool_calls" in msg else "stop"
            return httpx.Response(200, json=dict(
                id="demo", created=1, model="test", object="chat.completion",
                choices=[dict(index=0, message=dict(role="assistant", **msg), finish_reason=reason)]))

        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond), redirect_stdout(io.StringIO()):
            code = main(["查 INC-204", "--max-steps", "3", "--trace", "--json"])
        data = json.loads(next(self.root.glob("*/single.json")).read_text())
        self.assertEqual(code, 0)
        self.assertEqual(data["state"]["trial"], 1)
        self.assertEqual(data["summary"]["searches"], 1)
        first, second, last = [c["input"] for c in data["calls"] if c["stage"] == "react_step"]
        self.assertEqual([first["tool_choice"], second["tool_choice"]], ["required", "required"])
        self.assertEqual(last["tool_choice"]["function"]["name"], "finish")
        self.assertEqual(last["tools"], first["tools"])
        self.assertEqual(len(last["tools"]), 3)
        self.assertIn("[Protocol]", last["messages"][-1]["content"])

    def test_missing_draft_retry_uses_prior_documents_in_finish_and_evaluation(self):
        messages = iter([
            {"content": '{"steps":["查复盘","提交"]}'},
            self.tool_call("search_docs", {"query": "INC-204"}),
            {"content": "缺少工具调用"},
            {"content": '{"passed":false,"feedback":"原文足够，补交答案","missing_evidence":[]}'},
            self.tool_call("finish", {"answer": "INC-204 需幂等校验"}),
            {"content": '{"passed":true,"feedback":"通过"}'},
        ])

        def respond(request):
            msg = next(messages)
            reason = "tool_calls" if "tool_calls" in msg else "stop"
            return httpx.Response(200, json=dict(
                id="demo", created=1, model="test", object="chat.completion",
                choices=[dict(index=0, message=dict(role="assistant", **msg), finish_reason=reason)]))

        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond), redirect_stdout(io.StringIO()):
            code = main(["查 INC-204", "--max-steps", "2", "--trace", "--json"])
        data = json.loads(next(self.root.glob("*/single.json")).read_text())
        self.assertEqual(code, 0)
        self.assertEqual(data["summary"]["searches"], 1)
        retry = [c for c in data["calls"] if c["trial"] == 2]
        self.assertEqual([c["stage"] for c in retry], ["react_step", "evaluate"])
        self.assertEqual(retry[0]["input"]["tool_choice"]["function"]["name"], "finish")
        for call in retry:
            text = call["input"]["messages"][-1]["content"]
            self.assertIn("消费记录与库存更新在同一事务提交", text)
            self.assertIn("原文足够，补交答案", text)
