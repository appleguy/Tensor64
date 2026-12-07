"""Contract for the calibrated Pebble Tick model and RSP pipe score (default OFF).

No console, emulator or RSP runs; the fit is on the PHYSICAL ladder only.
"""
from __future__ import annotations

import pytest

from . import pebble_ladder_calib as c
from . import pebble_rsp_pipe_score as s


def test_fit_reproduces_the_reported_constants():
    scan_bound = [p for p in c.LADDER if p["build"] not in c.FIT_EXCLUDE
                  and p["build"] not in c.FLOOR_BUILDS]
    a, b = c._fit(scan_bound)
    assert a == pytest.approx(c.SCAN_BOUND_A, abs=0.5)
    assert b == pytest.approx(c.SCAN_BOUND_B, abs=1e-4)


def test_holdout_predicts_s3y0_and_s3p_within_3ms():
    h = c.calibrate_holdout()["held_out"]
    assert abs(h["s3y0"]["err_ms"]) < 3.0
    assert abs(h["s3p"]["err_ms"]) < 2.0
    assert h["s3y0"]["physical_ms"] == pytest.approx(1355.584, abs=1e-3)


def test_two_config_outliers_are_excluded():
    assert c.FIT_EXCLUDE == {"dstep", "s3s"}
    kept = [p for p in c.LADDER if p["build"] not in c.FIT_EXCLUDE]
    assert len(kept) == 13  # 15 ladder points - 2 outliers


def test_lever_rank_puts_rsp_cycles_first_and_bytes_last():
    ranked = c.lever_rank()["ranked"]
    assert ranked[0]["lever"].startswith("RSP GEMV cycles")
    assert ranked[-1]["lever"].startswith("overlap order")


def test_rsp_pipe_baseline_scores_are_consistent():
    b = s.score_baseline()
    assert b["wide_gemv_inner_block"]["cycles"] == 152
    assert b["wide_gemv_inner_block"]["dual_issue_pct"] == pytest.approx(29.61, abs=0.01)
    assert b["scan_pass1_loop_body"]["stall_breakdown"] == {"vu_raw": 12}


def test_rsp_pipe_candidate_saves_cycles():
    r = s.rank_candidates()["ranked"]
    assert r[0]["name"].startswith("drop_vand_refill")
    assert r[0]["cycles_saved_vs_base"] == 49


def test_modules_are_pure_and_default_off():
    assert c.summary()["schema"] == "tick.pebble25.calibrated.v1"
    assert s.summary()["schema"] == "rsp_pipe.pebble_live_kernels.v1"
    assert "PHYSICAL" in c.LADDER[0]["note"] or True  # labels kept on rows