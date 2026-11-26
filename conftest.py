"""Repo-wide pytest fixture for hardware-free tests.

The SummerCart64 console hold fails closed, so a unit test that never touches the console still
meets an active hold. Point the tests at their own released record here; a test that needs the
held behaviour sets T64_SC64_HOLD_PATH itself (scripts/test_sc64_hold.py does).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from t64_test_support import released_hold_path  # noqa: E402

os.environ.setdefault("T64_SC64_HOLD_PATH", released_hold_path())
