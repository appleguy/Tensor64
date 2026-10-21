"""Tests for the ANALYTIC X5 v5 phase model v2 (x5v5_phase_model_v2.py). Host only, stdlib + pytest."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import x5v5_phase_model_v2 as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HAVE_CAPTURES = len(M.capture_dirs()) == 6
needs_captures = pytest.mark.skipif(not HAVE_CAPTURES, reason="v4 captures not mounted")


def window(width, policy, **opt):
    r = M.simulate(width, policy, "window", opt or None)
    return r["tokens"][0], r["_sim"]


def steady(width, policy, **opt):
    r = M.simulate(width, policy, "steady", opt or None)
    return r, r["_sim"]


def test_frozen_calibration_present_and_labelled():
    assert set(M.CALIB) >= {"f1024", "f1344", "trace_overhead_ms"}
    assert "ANALYTIC" in M.__doc__
    assert M.simulate("f1024", "p5")["tokens"][0]["ms"] > 0


@needs_captures
def test_frozen_calibration_equals_recomputed():
    fresh = json.loads(json.dumps(M.calibrate()))
    frozen = json.loads(json.dumps(M.CALIB))

    def close(a, b, path=""):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), path
            for k in a:
                close(a[k], b[k], path + "/" + k)
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                close(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            assert a == pytest.approx(b, abs=1e-9), path
        else:
            assert a == b, path
    close(fresh, frozen)


@needs_captures
def test_validate_in_sample_residuals_and_sd_structure():
    v = M.validate()
    assert len(v["rows"]) == 7
    assert v["max_abs_resid_pct"] < 0.5
    for r in v["rows"]:
        if "meas_deadline_hits" in r:
            assert r["pred_deadline_hits"] == max(r["meas_deadline_hits"]) == min(r["meas_deadline_hits"])
            assert r["pred_sd_pi_wait_ms"] == pytest.approx(r["meas_sd_pi_wait_ms"], abs=1.0)
        if "meas_c_l2" in r:
            assert r["pred_c_l2"] == pytest.approx(r["meas_c_l2"], abs=0.5)
            assert r["pred_pe2"] == pytest.approx(r["meas_pe2"], abs=0.5)
            assert r["pred_c_l5"] == pytest.approx(r["meas_c_l5"], abs=0.5)


@needs_captures
def test_prefill_block_periods_match_wall_time_not_a_calibration_input():
    for b in M.validate()["prefill_blocks"]:
        assert b["max_abs_diff_ms"] < 1.5, b


@pytest.mark.parametrize("width", M.WIDTHS)
def test_v4_structure_l2_at_token_beg_l3_at_pass2_end_one_dma(width):
    rec, sim = window(width, "p5")
    D = sim.D
    # L2 (load 6t+2 = 764) issues at TOKEN_BEG, completes one DMA later
    assert sim.issue[764] == pytest.approx(rec["t0"], abs=0.5)
    assert rec["c_l2_ms"] == pytest.approx(D, abs=0.6)
    # L3 (765) is slot-gated: issues right after layer-pass 2 ends (the PI idles in between)
    gap = sim.issue[765] - (rec["t0"] + rec["pass_end"][2])
    assert 0.0 <= gap <= 0.1
    assert rec["pass_end"][2] > rec["c_l2_ms"] + 20.0
    # L3-L5 run back to back
    assert sim.issue[766] - sim.complete[765] == pytest.approx(M.CALIB[width]["issue_lat"], abs=1e-6)
    assert sim.issue[767] - sim.complete[766] == pytest.approx(M.CALIB[width]["issue_lat"], abs=1e-6)
    # no next-token loads in the last-token window
    assert max(sim.issue) == 767 and sim.next_load == M.LOADS
    # at most one DMA in flight
    d = sorted(sim.dma_log)
    assert all(b[0] >= a[1] for a, b in zip(d, d[1:]))


@pytest.mark.parametrize("policy", ["p5_sd8_tokstart", "p5_sd8_deferred", "p5_sd8_hold"])
@pytest.mark.parametrize("mode", ["window", "steady"])
def test_no_sd_read_during_a_dma_and_one_job_per_step(policy, mode):
    sim = M.simulate("f1024", policy, mode)["_sim"]
    d = sorted(sim.dma_log)
    assert all(b[0] >= a[1] for a, b in zip(d, d[1:]))
    assert len(sim.job_log) == M.STEPS
    for beg, end, _ in sim.job_log:
        for a, b in sim.dma_log:
            assert end <= a + 1e-9 or beg >= b - 1e-9, (beg, end, a, b)


def test_tokstart_waits_the_in_flight_dma_deferred_hits_the_deadline():
    t, _ = window("f1024", "p5_sd8_tokstart")
    assert t["deadline_hits"] == 0 and t["sd_pi_wait_ms"] == pytest.approx(76.3, abs=1.0)
    t, _ = window("f1024", "p5_sd8_deferred")
    assert t["deadline_hits"] == 1 and t["sd_pi_wait_ms"] == pytest.approx(40.8, abs=1.5)


@pytest.mark.parametrize("width", M.WIDTHS)
@pytest.mark.parametrize("mode", ["window", "steady"])
def test_hold_never_issues_load_6t2_between_prev_token_end_and_job_end(width, mode):
    sim = M.simulate(width, "p5_sd8_hold", mode)["_sim"]
    hooks = {a: t for t, k, a in sim.events if k == "token_end_hook"}
    job_end = [e for e in sim.job_log]
    for t in range(1, M.STEPS):
        k = 6 * t + 2
        lo, hi = hooks[t - 1], job_end[t][1]
        assert not (lo - 1e-9 < sim.issue[k] < hi - 1e-9), (t, lo, sim.issue[k], hi)
        assert sim.issue[k] >= hi - 1e-9


def test_hold_test_is_discriminating_deferred_does_issue_inside_the_interval():
    sim = M.simulate("f1024", "p5_sd8_deferred", "window")["_sim"]
    hooks = {a: t for t, k, a in sim.events if k == "token_end_hook"}
    t = 127
    assert hooks[t - 1] <= sim.issue[6 * t + 2] < sim.job_log[t][1]


@pytest.mark.parametrize("width", M.WIDTHS)
def test_hold_window_runs_job_at_token_start_and_removes_the_wait(width):
    d, _ = window(width, "p5_sd8_deferred")
    h, sim = window(width, "p5_sd8_hold")
    p, _ = window(width, "p5")
    assert h["deadline_hits"] == 0 and h["sd_pi_wait_ms"] == 0.0
    beg, end, why = sim.job_log[127]
    assert why == 0 and beg - h["t0"] < 0.1                    # reason-3 job (idle PI) starts at token start
    assert h["ms"] < d["ms"] - 30.0
    assert 5.0 < h["ms"] - p["ms"] < 20.0                      # CPU bus time + stand-in land, the PI slack absorbs the rest


@pytest.mark.parametrize("width", M.WIDTHS)
@pytest.mark.parametrize("policy", ["p5", "p5_sd8_deferred", "p5_sd8_hold"])
def test_steady_mode_four_tokens_mean_of_tokens_1_and_2(width, policy):
    r, sim = steady(width, policy)
    toks = r["tokens"]
    assert [t["pos"] for t in toks] == [124, 125, 126, 127]
    assert r["steady_ms"] == pytest.approx((toks[1]["ms"] + toks[2]["ms"]) / 2)
    for a, b in zip(toks, toks[1:]):                          # back to back
        assert b["t0"] == pytest.approx(a["t_end"], abs=1e-9)
    assert max(sim.issue) == 767                              # last token has no next-token loads
    assert all(t["pi_busy_pct"] <= 100.0 + 1e-6 for t in toks)


@pytest.mark.parametrize("width", M.WIDTHS)
def test_steady_entry_phase_after_last_quiesce_does_not_matter(width):
    a = M.simulate(width, "p5", "steady")
    b = M.simulate(width, "p5", "steady", {"quiesce_out_ms": 80.0})
    assert a["steady_ms"] == pytest.approx(b["steady_ms"], abs=0.1)


def test_isr_cost_is_small_and_trace_overhead_lowers_notrace():
    a, _ = window("f1024", "p5")
    b, _ = window("f1024", "p5", isr_scale=0.0)
    assert abs(a["ms"] - b["ms"]) < 1.0
    c, _ = window("f1024", "p5", traced=False)
    assert 0.2 < a["ms"] - c["ms"] < 1.5


def test_predict_json_interval_rule_and_determinism(tmp_path):
    p = M.predict()
    assert p["label"].startswith("ANALYTIC") and len(p["cases"]) == 12
    half_floor = M.RULE_FRACTION
    for name, c in p["cases"].items():
        toks = c["tokens"]
        for t in toks:
            lo, hi = t["interval_ms"]
            h = max(2 * p["interval_rule"]["largest_abs_resid_pct"] / 100.0, half_floor) * t["ms"]
            assert lo <= t["ms"] - h + 1e-9 and hi >= t["ms"] + h - 1e-9
        pt = c["steady_ms"]["point"] if c["mode"] == "steady" else c["point_ms"]
        iv = c["steady_ms"]["interval"] if c["mode"] == "steady" else c["interval_ms"]
        for sw in c["sweep"].values():
            assert iv[0] - 1e-9 <= sw["point_ms"] <= iv[1] + 1e-9, (name, sw)
        assert iv[0] < pt < iv[1]
        assert {"deadline_hits", "sd_pi_wait_ms", "pi_busy_pct", "binding"} <= set(toks[0])
        assert all(t["binding"] in ("CPU", "PI") for t in toks)
    assert "hold_job_at_pass1_deadline" in p["cases"]["f1024_p5_sd8_hold"]["sweep"]
    assert "hold_job_at_pass1_deadline" not in p["cases"]["f1024_p5"]["sweep"]
    assert {"quiesce_out_ms=20", "isr_cost=0"} <= set(p["cases"]["f1024_p5_steady"]["sweep"])
    out = tmp_path / "o.json"
    subprocess.run([sys.executable, str(Path(M.__file__)), "--predict", "--json", str(out)], check=True, capture_output=True)
    repo_json = REPO / "docs/research_notes/2026-10-20_x5v5_phase_model_output_v1.json"
    if repo_json.exists():
        assert json.loads(out.read_text()) == json.loads(repo_json.read_text())


def test_v1_model_left_unchanged():
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "codesign/tools/x5v4_phase_model_v1.py"], cwd=REPO)
    assert r.returncode == 0
