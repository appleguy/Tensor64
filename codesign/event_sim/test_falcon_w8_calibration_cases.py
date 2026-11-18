from collections import Counter
import json
from pathlib import Path

import pytest

from codesign.event_sim.falcon_w8_calibration_cases import select


def trace():
    rows = []
    for phase in range(3):
        for direct in (0, 1):
            for i in range(5):
                rows.append(f"1,{phase},{i},{1000+i},16,{0 if direct else 32},"
                            f"{8192 if direct else 8160},{direct}")
    return "\n".join(rows).encode()


def test_samples_occurrences_and_keeps_branch_geometry():
    out = select(trace())
    assert len(out) == 18
    assert [row[1] for row in out[:3]] == [0, 2, 4]
    assert [row[-3:] for row in out[:4]] == [(32, 8160, 0)] * 3 + [(0, 8192, 1)]


def test_fails_closed_on_missing_or_illegal_class():
    with pytest.raises(ValueError, match="missing"):
        select(b"0,1,0,1000,16,0,8192,1")
    with pytest.raises(ValueError, match="invalid"):
        select(trace().replace(b",16,0,8192,1", b",16,1,8191,1"))


def test_receipt_has_every_phase_and_branch():
    folder = Path(__file__).parent
    r = json.loads((folder / "falcon_w8_calibration_cases_receipt.json").read_text())
    t = json.loads((folder / "falcon_w8_command_tick_receipt.json").read_text())
    assert r["trace_sha256"] == t["csv_sha256"]
    assert r["pi_dom1"] == [5, 4, 15, 0]
    counts = Counter((c["phase"], c["original_direct"]) for c in r["cases"])
    assert sorted(counts.values()) == [1, 3, 3, 3, 3, 3]
    assert all(c["sectors"] == 16 for c in r["cases"])
