import hashlib
import json
from pathlib import Path

import pytest

from .audit_falcon_w8_transport_identifiability import audit, feature

PLAN = Path(__file__).with_name("falcon_w8_stream_replay_receipt.json").read_bytes()


CONTRAST = Path(__file__).with_name("falcon_w8_calibration_contrasts_receipt.json").read_bytes()


def log(adjust_heldout=0, plan=PLAN):
    p = json.loads(plan)
    parts = [*p["calibration_slices"], p["heldout_slice"]]
    digest = hashlib.sha256(plan).hexdigest()
    rows = [f"T64SDREPLAY,BEGIN,plan={digest},parts={len(parts)},tick_hz=46875000"]
    for i, item in enumerate(parts):
        n = item["commands"]
        raw = 80*n + 32*(item["request_bytes"]//512)
        if i == len(parts) - 1:
            raw += adjust_heldout
        rows.append(f'T64SDREPLAY,ROW,part={i},name={item["name"]},timed={n},checked={n},'
                    f'raw={raw},wrapper={2*raw},sector={item["ordered_sector_crc32"]},'
                    f'useful={item["ordered_useful_crc32"]},timed_rc=0,check_rc=0')
    return "\n".join(rows+["T64SDREPLAY,END,pass=1"])


def test_expected_exact_alias_and_holdout_nonidentifiability():
    result = audit(PLAN)
    item = result["models"]["plus_short_indicator"]
    assert item["rank"] == 3 and item["columns"] == 4
    assert not item["transport_holdout_estimable"]
    assert result["short_count_alias_holds_calibration"]
    assert result["alias_implied_holdout_short_count"] == 244
    assert result["holdout_features"][3] == 275
    assert result["models"]["plus_logical_boundaries"]["relative_prediction_error_bound_multiplier"] > 5
    assert not result["captured_log_parsed"] and not result["physical_provenance_verified"]


def test_heldout_change_never_changes_fit():
    a, b = (audit(PLAN, log(delta))["models"]["command_plus_bytes"]["raw_ticks"] for delta in (0, 1000))
    assert a["relative_error_vs_heldout"] == 0
    assert b["calibration_only_prediction_ticks"] == a["calibration_only_prediction_ticks"]
    assert b["actual_heldout_ticks"] == a["actual_heldout_ticks"] + 1000
    assert b["relative_error_vs_heldout"] < 0


def test_refuse_changed_plan_and_capture():
    with pytest.raises(ValueError):
        audit(PLAN+b" ")
    with pytest.raises(ValueError):
        audit(PLAN, log().replace("END,pass=1", "END,pass=0"))


def test_contrast_unaliases_fourth_term_with_frozen_holdout():
    p, q = json.loads(PLAN), json.loads(CONTRAST)
    assert p["heldout_slice"] == q["heldout_slice"]
    assert p["calibration_slices"] == q["calibration_slices"][:4]
    extras = q["calibration_slices"][4:]
    assert [x["window"] for x in extras] == [2, 3, 4, 5]
    assert all(32 <= x["commands"] <= 240 and x["read_last"] - x["read_first"] < 5
               for x in extras)
    assert len({feature(x) for x in q["calibration_slices"]}) == 8
    result = audit(CONTRAST)
    item = result["models"]["plus_short_indicator"]
    assert item["rank"] == 4 and item["transport_holdout_estimable"]
    assert item["condition_number"] > 1000
    assert 2 < item["relative_prediction_error_bound_multiplier"] < 3
    assert not result["short_count_alias_holds_calibration"]


def test_contrast_captures_holdout_without_using_it_for_fit():
    a, b = (audit(CONTRAST, log(delta, CONTRAST))["models"]["plus_short_indicator"]["raw_ticks"]
            for delta in (0, 1000))
    assert a["relative_error_vs_heldout"] == 0
    assert b["calibration_only_prediction_ticks"] == a["calibration_only_prediction_ticks"]
    assert b["actual_heldout_ticks"] == a["actual_heldout_ticks"] + 1000
    with pytest.raises(ValueError):
        audit(CONTRAST, log())
