import hashlib
import json
from pathlib import Path

import pytest

from .audit_capture import verify
from .gen_plan import unpack

PLAN = Path(__file__).resolve().parents[3] / "codesign/event_sim/falcon_w8_stream_replay_receipt.json"


def good_log():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    parts = [*plan["calibration_slices"], plan["heldout_slice"]]
    return "\n".join(
        [f"T64SDREPLAY,BEGIN,plan={hashlib.sha256(raw).hexdigest()},parts=5,tick_hz=46875000"] +
        [f"T64SDREPLAY,ROW,part={i},name={p['name']},timed={p['commands']},checked={p['commands']},"
         f"raw=1000,wrapper=1234,sector={p['ordered_sector_crc32']},useful={p['ordered_useful_crc32']},"
         "timed_rc=0,check_rc=0" for i, p in enumerate(parts)] + ["T64SDREPLAY,END,pass=1"]
    ), raw


def test_complete_capture_reconciles_frozen_holdout():
    log, plan = good_log()
    result = verify(log, plan)
    assert result["parts"][-1]["commands"] == 12851
    assert not result["physical_attestation"]


@pytest.mark.parametrize("old,new", [
    ("pass=1", "pass=0"), ("part=1,", "part=0,"), ("checked=12851", "checked=12850"),
    ("raw=1000", "raw=1235"), ("check_rc=0", "check_rc=1"), ("tick_hz=46875000", "tick_hz=46000000"),
])
def test_rejects_changed_capture(old, new):
    log, plan = good_log()
    assert old in log
    with pytest.raises(ValueError):
        verify(log.replace(old, new), plan)


def test_wrong_original_trace_fails_before_slicing():
    with pytest.raises(ValueError, match="wrong ordered trace"):
        unpack(b"not the trace", json.loads(PLAN.read_bytes()))
