"""expected_sd_lookups returns (lba, entry) tuples for stand-in and real Engram (regression: stand-in once returned the function)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.t64_quality import verify_heldout_x5_v6 as v  # noqa: E402

IDS = [(i * 2654435761) % 8191 for i in range(v.PROMPT_LEN)]


def test_standin_lookups_are_tuples() -> None:
    want = v.expected_sd_lookups(IDS, real=False)
    assert len(want) == 8
    assert all(isinstance(w, tuple) and len(w) == 2 for w in want)
    assert want == [v.lookup(IDS, v.PROMPT_LEN - 1, j) for j in range(8)]


def test_real_lookups_use_real_hash() -> None:
    want = v.expected_sd_lookups(IDS, real=True)
    assert want == [v.real_lookup(IDS, v.PROMPT_LEN - 1, j) for j in range(8)]
    assert want != v.expected_sd_lookups(IDS, real=False)
