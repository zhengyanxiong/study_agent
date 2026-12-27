import unittest
from unittest.mock import patch

from lc_agent.cases import Case, check_case
from lc_agent.schemas import Evaluation
from lc_agent.tests.test_stage2_langchain import FakeBrain, make_agent


def search(query, **filters):
    return "查", [["search_docs", dict(query=query, **filters)]]


FINISH = ("提交", [["finish", {"answer": "原文对比"}]])
PASS = Evaluation(passed=True, feedback="通过")


class EvidenceTests(unittest.TestCase):
    def test_retry_submission_reuses_originals_without_replanning(self):
        brain = FakeBrain(actions=[search("任务队列", doc_type="spec", module="queue"),
                                   search("INC-204"), FINISH, FINISH],
                          evaluations=[Evaluation(passed=False, feedback="缺少对比结论"), PASS])
        with patch.object(brain, "evaluate", wraps=brain.evaluate) as judge:
            state = make_agent(brain).run("u", "对比规范和复盘")
        self.assertTrue(state.success)
        self.assertEqual((state.trial, brain.plan_calls, brain.reflect_calls), (2, 1, 0))
        self.assertTrue(brain.last_act_kwargs["force_finish"])
        self.assertEqual(state.plan_source, "reuse")
        for text in [brain.last_act_kwargs["trajectory"], judge.call_args.kwargs["trajectory"]]:
            self.assertIn("消费记录与库存更新", text)
            self.assertIn("Redis Streams", text)
            self.assertIn("缺少对比结论", text)
        self.assertEqual(len(state.evidence.queries), 2)

    def test_only_missing_document_is_fetched(self):
        brain = FakeBrain(actions=[search("INC-204"), FINISH, search("INC-204 修复"),
                                   search("INC-305"), FINISH],
                          evaluations=[Evaluation(passed=False, feedback="需补查", missing_evidence=["INC-305"]), PASS])
        agent = make_agent(brain)
        with patch.object(brain, "plan", wraps=brain.plan) as planner:
            state = agent.run("u", "对比复盘")
        self.assertTrue(state.success)
        self.assertIn("消费记录与库存更新", planner.call_args.kwargs["memories"])
        self.assertIn("仅补查这些缺口：INC-305", brain.last_act_kwargs["trajectory"])
        self.assertEqual(state.evidence.documents["INC-204"].trial, 1)
        self.assertEqual(state.evidence.documents["INC-305"].trial, 2)
        result = check_case(Case(id="test", goal="对比", max_searches=2), state, [])
        self.assertEqual((result["search_requests"], result["searches"], result["search_cache_hits"]), (3, 2, 1))

    def test_filtered_queries_task_scope_and_no_negative_cache(self):
        query = search("任务队列", module="queue", doc_type="spec")
        brain = FakeBrain(actions=[query, query, search("任务队列", module="queue", doc_type="postmortem"),
                                   search("INC-204", module="memory"), FINISH, query, FINISH])
        agent = make_agent(brain, max_steps=5)
        state = agent.run("u", "测试")
        self.assertEqual(state.trajectory[1]["retrieval"], "cache")
        self.assertIn("INC-204", state.trajectory[2]["observation"])
        self.assertIn("未检索到", state.trajectory[3]["observation"])
        self.assertEqual(len(state.evidence.queries), 2)
        second = agent.run("u", "测试")
        self.assertNotIn("retrieval", second.trajectory[0])
        self.assertEqual(set(second.evidence.documents), {"SPEC-QUEUE"})

    def test_no_search_without_gap_when_other_tools_required(self):
        brain = FakeBrain(actions=[search("INC-204"), FINISH, search("INC-305"),
                                   ("算", [["run_python", {"code": "result = 42"}]]), FINISH],
                          evaluations=[Evaluation(passed=False, feedback="还需计算", needs_other_tools=True), PASS])
        state = make_agent(brain).run("u", "查资料并计算")
        self.assertTrue(state.success)
        self.assertEqual(state.trajectory[2]["retrieval"], "blocked")
        self.assertIn("42", state.trajectory[3]["observation"])
        self.assertNotIn("INC-305", state.evidence.documents)
