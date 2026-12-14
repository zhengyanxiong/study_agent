"""阶段二：LangChain 版 Plan + ReAct + Reflexion。

入口：python -m lc_agent "目标" --verbose
"""

from .agent import LangChainResearchAgent
from .brain import LangChainBrain
from .config import LangChainConfig, LangChainConfigError
from .memory import LongTermMemory
from .tools import build_tools

__all__ = [
    "LangChainResearchAgent",
    "LangChainBrain",
    "LangChainConfig",
    "LangChainConfigError",
    "LongTermMemory",
    "build_tools",
]
