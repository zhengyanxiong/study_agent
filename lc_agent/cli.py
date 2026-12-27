"""命令行入口：参数和输出格式与原生版对齐，方便两版直接 diff。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import List, Optional

# 允许 python lc_agent/cli.py 这种直接跑脚本的方式：
# 脚本模式下 sys.path[0] 是 lc_agent/，仓库根目录不在里面，common_data 会找不到。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common_data import AgentState, MemoryItem
from lc_agent.agent import LangChainResearchAgent
from lc_agent.brain import LangChainBrain
from lc_agent.cases import Case, check_case, load_cases
from lc_agent.config import LangChainConfig, LangChainConfigError
from lc_agent.memory import LongTermMemory
from lc_agent.tools import build_tools
from model_trace import new_run, recording, save_json


def _truncate(text: object, limit: int = 600) -> str:
    value = str(text)
    return value if len(value) <= limit else value[:limit] + "…（截断）"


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
        logging.getLogger(__name__).debug("未安装 python-dotenv，跳过 .env 加载")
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
    print(f"结果：{state.status}（trial={state.trial}）")
    print(f"计划（来源：{state.plan_source}）：")
    for index, step in enumerate(state.plan, start=1):
        print(f"  {index}. {step}")

    print("执行轨迹：")
    for item in state.trajectory:
        print(
            f"  trial={item.get('trial')} step={item.get('step')} "
            f"[{item.get('source')}]"
        )
        print(f"    thought    : {_truncate(item.get('thought'), 300)}")
        print(f"    action     : {_truncate(item.get('action'), 300)}")
        print(f"    observation: {_truncate(item.get('observation'), 600)}")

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


def run_case(case: Case, args, directory: Path | None):
    """每条用例独立创建 Agent 和记忆，保留进程内索引缓存。"""
    path = directory / f"{case.id}.json" if directory else None
    data = dict(case=case.model_dump(), calls=[], offline=args.offline, docs_only=args.docs_only,
                max_steps=args.max_steps, max_trials=args.max_trials)
    started = perf_counter()
    with recording(path, data):
        try:
            agent = _build_agent(args)
            try:
                state = agent.run(user_id="u_001", goal=case.goal)
            finally:
                if agent.brain is not None:
                    agent.brain.model.http_client.close()
            data["state"] = asdict(state)
            data["summary"] = check_case(case, state, data["calls"])
        except Exception as exc:
            data["summary"] = dict(id=case.id, passed=False, failures=[type(exc).__name__])
            raise
        finally:
            data["elapsed_ms"] = round((perf_counter() - started) * 1000, 1)
            if "summary" in data:
                data["summary"]["elapsed_ms"] = data["elapsed_ms"]
    return state, data["summary"]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lc_agent",
        description="阶段二：LangChain 版个人开发助手（Plan + ReAct + Reflexion）",
    )
    parser.add_argument("goal", nargs="?")
    parser.add_argument("--trace", action="store_true", help="记录完整模型请求和响应到 .agent-runs/")
    parser.add_argument("--cases", type=Path, help="执行 JSON 用例集并自动记录完整模型调用")
    parser.add_argument("--model", default=None, help="中转站模型名，默认读取 RELAY_MODEL")
    parser.add_argument("--timeout", type=float, default=60.0, help="单次请求超时（秒）")
    parser.add_argument("--max-trials", type=int, default=2, help="最大反思重试轮次")
    parser.add_argument("--max-steps", type=int, default=4, help="每轮最大 ReAct 步数")
    parser.add_argument("--offline", action="store_true", help="不调用 LLM，只跑本地兜底流程")
    parser.add_argument("--docs-only", action="store_true", help="知识库问答，仅允许检索和提交答案")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出完整状态")
    parser.add_argument("--verbose", action="store_true", help="输出控制流与模型调用日志")
    args = parser.parse_args(argv)
    if args.cases and args.goal:
        parser.error("--cases 与单个目标不能同时使用")

    _configure_logging(args.verbose)
    _load_dotenv_safely()

    if args.cases:
        try:
            cases = load_cases(args.cases)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        directory = new_run()
        print(f"记录目录：{directory}", file=sys.stderr)
        results = []
        for case in cases:
            try:
                _, result = run_case(case, args, directory)
            except Exception as exc:
                result = dict(id=case.id, passed=False, failures=[type(exc).__name__])
            results.append(result)
            print(case.id, "PASS" if result["passed"] else "FAIL", *result["failures"], file=sys.stderr)
            save_json(directory / "summary.json", results)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(r["passed"] for r in results) else 1

    directory = new_run() if args.trace else None
    if directory:
        print(f"记录目录：{directory}", file=sys.stderr)
    case = Case(id="single", goal=args.goal or "用 Python 计算 1 到 100 的平方和，并给出结果")
    state, _ = run_case(case, args, directory)
    if args.json:
        print(json.dumps(asdict(state), ensure_ascii=False, indent=2))
    else:
        _print_state(state)
    return 0 if state.success else 1


def _build_agent(args):
    tools = build_tools(offline=args.offline, docs_only=args.docs_only)
    brain: Optional[LangChainBrain] = None
    if args.offline:
        print("[Info] --offline 已启用：只验证控制流与本地兜底。", file=sys.stderr)
    else:
        try:
            brain = LangChainBrain(
                LangChainConfig(model=args.model, timeout=args.timeout), tools=tools
            )
        except LangChainConfigError as exc:
            if args.cases:
                raise
            print(f"[Warn] 未启用 LLM：{exc}", file=sys.stderr)
            print("[Warn] 本次将使用本地兜底流程。", file=sys.stderr)
            tools = build_tools(offline=True, docs_only=args.docs_only)

    return LangChainResearchAgent(
        tools=tools,
        memory=build_default_memory(),
        brain=brain,
        max_trials=args.max_trials,
        max_steps_per_trial=args.max_steps,
    )


if __name__ == "__main__":
    raise SystemExit(main())
