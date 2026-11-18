import json
from pathlib import Path

import pytest

from codesign.event_sim.monad_window32_capture import U32, inspect, read_plan, unwrap


def test_wrap_and_upper_bound():
    assert unwrap([U32 - 3, 10], [U32 - 2, 15]) == [U32 - 3, 13]
    with pytest.raises(ValueError, match="cannot fit"):
        unwrap([U32 - 3, 10], [U32 - 2, 12])


def test_ambiguous_wrapped_wall_not_accepted():
    with pytest.raises(ValueError, match="ambiguous"):
        unwrap([5], [U32])


def test_body_and_tied_head_read_shapes():
    assert read_plan(False) == {"calls": 1858, "sector_bytes": 109118464}
    assert read_plan(True) == {"calls": 1922, "sector_bytes": 113312768}


def test_regenerate_capture_receipt():
    receipt = json.loads(Path(__file__).with_name("monad_window32_capture.json").read_text())
    assert inspect() == receipt
    assert receipt["oracle_hidden_crcs_match"] == 0
    assert receipt["decode_argmax_and_run_overheads"] == "UNMEASURED"
