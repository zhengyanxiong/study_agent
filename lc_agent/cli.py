"""命令行入口：参数和输出格式与原生版对齐，方便两版直接 diff。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

# 允许 python lc_agent/cli.py 这种直接跑脚本的方式：
# 脚本模式下 sys.path[0] 是 lc_agent/，仓库根目录不在里面，common_data 会找不到。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common_data import AgentState, MemoryItem
from lc_agent.agent import LangChainResearchAgent
from lc_agent.brain import LangChainBrain
from lc_agent.config import LangChainConfig, LangChainConfigError
from lc_agent.memory import LongTermMemory
from lc_agent.tools import build_tools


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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lc_agent",
        description="阶段二：LangChain 版个人开发助手（Plan + ReAct + Reflexion）",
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

    brain: Optional[LangChainBrain] = None
    if args.offline:
        print("[Info] --offline 已启用：只验证控制流与本地兜底。", file=sys.stderr)
    else:
        try:
            brain = LangChainBrain(
                LangChainConfig(model=args.model, timeout=args.timeout)
            )
        except LangChainConfigError as exc:
            print(f"[Warn] 未启用 LLM：{exc}", file=sys.stderr)
            print("[Warn] 本次将使用本地兜底流程。", file=sys.stderr)

    agent = LangChainResearchAgent(
        tools=build_tools(offline=brain is None),
        memory=build_default_memory(),
        brain=brain,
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
