"""Test-only support shared by the hardware-free SC64 suites.

Nothing in the runtime imports this module. The console hold fails closed, so a hardware-free
test that simulates a session must point at its own *released* record instead of the host's
standing hold: tests then never depend on, or disturb, the real record.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import sc64_hold  # noqa: E402

_CACHE: dict[str, str] = {}


def released_hold_env() -> dict[str, str]:
    """Return {"T64_SC64_HOLD_PATH": <released record>} for tests that simulate a session."""
    path = _CACHE.get("path")
    if path is None:
        path = str(Path(tempfile.mkdtemp(prefix="t64-hold-test-")) / "hold.json")
        sc64_hold.release_hold(power_cycle_confirmed=True, approver="unit test fixture",
                               note="hardware-free suite", path=Path(path))
        _CACHE["path"] = path
    return {"T64_SC64_HOLD_PATH": path}


def released_hold_path() -> str:
    return released_hold_env()["T64_SC64_HOLD_PATH"]
