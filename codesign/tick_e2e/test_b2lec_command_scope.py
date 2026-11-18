import json
from pathlib import Path

import pytest

from .b2lec_command_scope import audit, fit, ring_crc, scope


def test_fit_separates_window_command_and_k_group():
    a, c, k = 800, 441, 524
    pts = [(n, g, a + n*c + n*g*k) for n in (2, 4, 8, 16) for g in (1, 2, 8)]
    assert fit(pts) == pytest.approx((a, c, k))
    result = scope(pts)
    assert result["n16_group_zero_intercept_ticks"] == a + 16*c
    assert [h["relative_error_pct"] for h in result["heldout_16"]] == [0] * 3


def test_insufficient_geometry_cannot_separate_intercepts():
    with pytest.raises(ValueError, match="command counts and group counts"):
        fit([(16, g, 8000 + 16*g*524) for g in (1, 2, 8)])


@pytest.mark.parametrize("log,error", [
    ("T64IRQ,FORMAT,format=1\nT64IRQ,DONE,ok=1", "wrong format"),
    ("T64IRQ,FORMAT,format=0", "terminal"),
    ("T64IRQ,FORMAT,format=0\nT64IRQ,DONE,ok=1", "ring coverage"),
])
def test_requires_format_terminal_and_complete_ring(log, error):
    with pytest.raises(ValueError, match=error):
        ring_crc(log, 0)


def test_replay_retained_command_windows():
    root = Path("/Volumes/NVM/Tensor64-Private/working")
    if not (root / "b2lec-console/abba").is_dir():
        pytest.skip("retained probe windows unavailable")
    receipt = Path(__file__).with_name("b2lec_command_scope_receipt.json")
    assert audit(root) == json.loads(receipt.read_text())
