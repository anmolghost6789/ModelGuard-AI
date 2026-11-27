"""Ensure 03_Source_Code is importable so `from src...` works cleanly in tests."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CODE_PARENT = Path(__file__).resolve().parent.parent
for p in (str(ROOT_DIR), str(CODE_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)
