"""Test the real guest control flow with a deterministic replacement for the cart."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def test_first_reads_and_bad_captures(tmp_path):
    if not shutil.which("cc"):
        pytest.skip("needs a host C compiler")
    script = Path(__file__).resolve().with_name("selftest.py")
    result = subprocess.run([sys.executable, "-B", script], cwd=tmp_path, capture_output=True,
                            check=True, text=True, timeout=90)
    assert json.loads(result.stdout) == {
        "host": True, "sanitized": False, "layout": 7, "guest_traces": 7,
        "guest_faults": 7, "field_mutations": 32, "framing": 6, "bindings": 5,
    }
