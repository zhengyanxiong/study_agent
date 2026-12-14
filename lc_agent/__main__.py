"""python -m lc_agent 的入口，也兼容直接 python lc_agent/__main__.py。"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lc_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
