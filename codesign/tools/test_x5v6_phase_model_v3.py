"""Tests for the ANALYTIC X5 v6 phase model v3 (x5v6_phase_model_v3.py). Host only, stdlib + pytest."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import x5v5_phase_model_v2 as V2  # noqa: E402
import x5v6_phase_model_v3 as M  # noqa: E402

BUILDS = M.BUILDS
W = "f1344"
HALF = 0.5   # any fixed value works for reproduction: both models use it identically
STEADY_POLICIES = [("p5_steady", "p5"), ("p5_sd8_hold_steady", "p5_sd8_hold")]


def steady(G, R, policy="p5", **opt):
    r = M.simulate(W, policy, "steady", opt or None, None, G, R)
    return r, r["_sim"]


def _strip(d, ref):
    """v3 dict restricted to the keys v2 has."""
    if isinstance(d, dict):
        return {k: _strip(v, ref[k]) for k, v in d.items() if k in ref}
    if isinstance(d, list):
        return [_strip(x, y) for x, y in zip(d, ref)]
    return d


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, abs=1e-9, rel=0), path
    else:
        assert a == b, path


@pytest.mark.parametrize("name,pol", STEADY_POLICIES)
def test_g3l2_reproduces_v2_predict_to_1e9(name, pol):
    """(G, R) = (3, 2), gap 0, v2 sweeps: identical to v2's predict() for the F1344 steady cases."""
    v2 = V2.predict(half_resid_pct=HALF)["cases"][f"{W}_{name}"]
    v3 = M.predict_case(W, pol, "steady", HALF, None, 3, 2, 0.0, extended=False)
    v3 = _strip(v3, v2)
    assert set(v3) == set(v2)
    _close(v3, v2)


def test_calibrated_constants_and_per_index_values_kept_for_3x2():
    K = M.CALIB[W]
    assert M.pass_class_consts(K, "cpu_pass", 3, 2) == K["cpu_pass"]
    assert M.pass_class_consts(K, "asoft_pass", 3, 2) == K["asoft_pass"]
    # loop-0 ~40.1 ms, loop-1 ~38.2 ms at F1344
    assert M.cpu_pass_class(K, 0, 0) == pytest.approx(40.14, abs=0.1)
    assert M.cpu_pass_class(K, 1, 0) == pytest.approx(38.2, abs=0.1)
    assert M.cpu_pass_class(K, 5, 1) == M.cpu_pass_class(K, 1, 1)          # r >= 1 -> r = 1
    c = M.pass_class_consts(K, "cpu_pass", 3, 3)
    assert len(c) == 18
    assert c[0] == M.cpu_pass_class(K, 0, 0) and c[4] == M.cpu_pass_class(K, 2, 0) == M.cpu_pass_class(K, 1, 0)


@pytest.mark.parametrize("build", list(BUILDS))
@pytest.mark.parametrize("policy", ["p5", "p5_sd8_hold"])
def test_no_deadlock_every_load_once_slot_rule(build, policy):
    G, R = BUILDS[build]
    r, sim = steady(G, R, policy, steady_gap_ms=M.STEADY_GAP_MS)
    assert [t["pos"] for t in r["tokens"]] == [124, 125, 126, 127]
    L = 2 * G
    assert sim.next_load == sim.LOADS == M.STEPS * L
    assert sorted(sim.issue) == list(range(sim.LOADS))                  # every load issued exactly once
    assert sorted(sim.complete) == list(range(sim.LOADS))
    assert max(sim.issue) == sim.LOADS - 1
    d = sorted(sim.dma_log)
    assert len(d) == sim.LOADS and all(b[0] >= a[1] for a, b in zip(d, d[1:]))   # one DMA in flight
    # slot rule: load k may not issue before the occupant of its slot (k-3) finished its last pass -> after pass_start of load k-3's
    # last pass has begun; with one DMA at a time this implies issue[k] >= complete[k-3]
    for k in range(M.SLOTS, sim.LOADS):
        assert sim.issue[k] >= sim.complete[k - M.SLOTS] - 1e-9


@pytest.mark.parametrize("build", list(BUILDS))
def test_hold_blocks_load_2Gt2_between_prev_token_end_and_job_end(build):
    G, R = BUILDS[build]
    sim = M.simulate(W, "p5_sd8_hold", "steady", {"steady_gap_ms": M.STEADY_GAP_MS}, None, G, R)["_sim"]
    hooks = {a: t for t, k, a in sim.events if k == "token_end_hook"}
    for t in range(1, M.STEPS):
        k = 2 * G * t + 2
        lo, hi = hooks[t - 1], sim.job_log[t][1]
        assert not (lo - 1e-9 < sim.issue[k] < hi - 1e-9), (t, lo, sim.issue[k], hi)


@pytest.mark.parametrize("pol", ["p5", "p5_sd8_hold"])
def test_steady_ms_monotone_in_G_and_R(pol):
    v = {b: steady(*BUILDS[b], pol, steady_gap_ms=M.STEADY_GAP_MS)[0] for b in BUILDS}
    for key in ("steady_ms", "wall_period_ms"):
        assert v["g3l2"][key] < v["g4l2"][key] < v["g5l2"][key]
        assert v["g3l2"][key] < v["g3l3"][key]
    # wider sweep without the gap term (R = 1 is outside the v6 builds: one pass per layer changes the slot gating)
    ms = [M.simulate(W, pol, "steady", None, None, G, 2)["steady_ms"] for G in (2, 3, 4, 5)]
    assert ms == sorted(ms) and len(set(ms)) == 4
    ms = [M.simulate(W, pol, "steady", None, None, 3, R)["steady_ms"] for R in (2, 3, 4)]
    assert ms == sorted(ms) and len(set(ms)) == 3


@pytest.mark.parametrize("build", ["g4l2", "g5l2"])
def test_pi_bound_period_at_least_2G_dma(build):
    G, R = BUILDS[build]
    r, _ = steady(G, R, "p5", steady_gap_ms=M.STEADY_GAP_MS)
    assert r["wall_period_ms"] >= 2 * G * M.CALIB[W]["dma_ms"]
    assert all(t["binding"] == "PI" for t in r["tokens"][1:3])


def test_compute_bound_period_at_least_cpu_sum_plus_head():
    G, R = BUILDS["g3l3"]
    K = M.CALIB[W]
    r, _ = steady(G, R, "p5", steady_gap_ms=M.STEADY_GAP_MS)
    floor = sum(M.pass_class_consts(K, "cpu_pass", G, R)) + K["tail_head"]
    assert len(M.pass_class_consts(K, "cpu_pass", G, R)) == 18
    assert r["wall_period_ms"] >= floor
    assert all(t["binding"] == "CPU" for t in r["tokens"][1:3])


def test_wall_period_includes_gap_and_pi_streams_during_it():
    a = M.simulate(W, "p5", "steady", None, None, 3, 3)
    b = M.simulate(W, "p5", "steady", {"steady_gap_ms": 2.5}, None, 3, 3)
    assert b["wall_period_ms"] - a["wall_period_ms"] == pytest.approx(2.5, abs=0.1)         # compute-bound: gap adds
    p = M.simulate(W, "p5", "steady", {"steady_gap_ms": 2.5}, None, 3, 2)
    assert p["wall_period_ms"] == pytest.approx(6 * M.CALIB[W]["dma_ms"], abs=1.5)         # v5: wall = PI bound (560.8)


def test_predict_json_structure(tmp_path):
    out = tmp_path / "p.json"
    subprocess.run([sys.executable, str(Path(M.__file__)), "--predict", "--json", str(out)], check=True, capture_output=True)
    p = json.loads(out.read_text())
    assert p["label"].startswith("ANALYTIC") and len(p["cases"]) == 8
    assert set(p["builds"]) == set(BUILDS)
    assert any("H-R2" in h for h in p["builds"]["g3l3"]["hypotheses"])
    assert any("H-G34" in h for h in p["builds"]["g5l2"]["hypotheses"])
    assert not any("H-R2" in h or "H-G34" in h for h in p["builds"]["g3l2"]["hypotheses"])
    for name, c in p["cases"].items():
        wp = c["wall_period_ms"]
        assert wp["interval"][0] < wp["point"] < wp["interval"][1]
        assert c["steady_ms"]["interval"][0] < c["point_ms"] < c["steady_ms"]["interval"][1]
        assert len(c["deadline_hits"]) == 4 and len(c["pi_busy_fraction"]) == 4
        assert c["bound"] in ("PI-bound", "compute-bound")
        assert all(0.0 <= f <= 1.0 + 1e-9 for f in c["pi_busy_fraction"])
    assert p["cases"]["g3l3_p5_steady"]["bound"] == "compute-bound"
    assert p["cases"]["g4l2_p5_steady"]["bound"] == "PI-bound" and p["cases"]["g5l2_p5_steady"]["bound"] == "PI-bound"
    assert p["cases"]["g3l2_p5_sd8_hold_steady"]["deadline_hits"] == [0, 1, 1, 1]          # as v5


def test_v2_left_unchanged():
    repo = Path(__file__).resolve().parents[2]
    for f in ("codesign/tools/x5v5_phase_model_v2.py", "codesign/tools/test_x5v5_phase_model_v2.py"):
        assert subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=repo).returncode == 0


@pytest.mark.parametrize("g", [3, 4, 5])
def test_sol10_scheduled_sd_read_is_pi_idle_and_before_l2(g):
    result = M.simulate(W, "p5_sd8_sched", "steady",
                        {"steady_gap_ms": M.STEADY_GAP_MS}, None, g, 2)
    sim = result["_sim"]
    assert len(sim.job_log) == M.STEPS
    assert all(rec["deadline_hits"] == 0 for rec in result["tokens"][1:3])
    assert sim.next_load == sim.LOADS == 2 * g * M.STEPS
    for start, end, why in sim.job_log:
        assert why in (1, 3, 0)
        assert not any(a < end and b > start for a, b in sim.dma_log)
    for tok in (125, 126):
        t0 = next(rec["t0"] for rec in result["tokens"] if rec["pos"] == tok)
        k = tok * 2 * g
        job = sim.job_log[tok]
        assert job[0] >= sim.complete[k + 1] - 1e-9
        assert sim.issue[k + 2] >= job[1] - 1e-9
    assert result["wall_period_ms"] > 2 * g * sim.D


def test_sol10_phase_breaks_optimistic_g4_early_poll_hypothesis():
    r3 = M.simulate(W, "p5_sd8_sched", "steady",
                    {"steady_gap_ms": M.STEADY_GAP_MS}, None, 3, 2)
    r4 = M.simulate(W, "p5_sd8_sched", "steady",
                    {"steady_gap_ms": M.STEADY_GAP_MS}, None, 4, 2)
    a, b = (x["wall_period_ms"] for x in (r3, r4))
    h3, h4 = (M.simulate(W, "p5_sd8_hold", "steady",
                        {"steady_gap_ms": M.STEADY_GAP_MS}, None, g, 2)["wall_period_ms"]
              for g in (3, 4))
    assert a < h3 - 5.0
    assert b > h4 - 2.0


# ---- SOL10 check-point rules (2026-10-22; tables from MEASURED-PHYS hold traces, sd_check_points_v1.json) ----
def _sched(g, **o):
    return M.simulate(W, "p5_sd8_sched", "steady", {"steady_gap_ms": M.STEADY_GAP_MS, **o}, None, g, 2)


def test_sd_check_default_rule_reproduces_frozen_sol10_v3():
    frozen = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/n64/heldout_x5_v6/sol10_v3_sim_predictions.json").read_text())
    for name, (g, _) in (("g3l2", (3, 2)), ("g4l2", (4, 2)), ("g5l2", (5, 2))):
        assert abs(_sched(g)["wall_period_ms"] - frozen["cases"][name]["wall_ms_token"]["point"]) < 1e-6


def test_sd_check_tables_are_consistent():
    for name in ("g3l2", "g4l2", "g5l2_real"):
        t = M.sd_check_table(name)
        cb, sb = t["rsp_callbacks_ms"], t["stage_boundaries_ms"]
        assert cb == sorted(cb) and sb == sorted(sb) and set(cb) <= set(sb)
        assert max(sb) < t["pass0_end_ms"] and t["hold_L1_ms"]["min"] <= t["hold_L1_ms"]["median"] <= t["hold_L1_ms"]["max"]


@pytest.mark.parametrize("rule", ["rsp_callbacks", "stage_boundaries"])
@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shift", [-1.2, 0.0, 1.2])
def test_sd_check_job_waits_for_held_completion_and_never_overlaps_pi(rule, g, shift):
    r = _sched(g, sd_check_rule=rule, l1_shift_ms=shift, sd_job_ms=6.74)
    s = r["_sim"]
    assert len(s.job_log) == M.STEPS and all(abs((e - b) - 6.74) < 1e-9 for b, e, _ in s.job_log)
    for b, e, _ in s.job_log:
        assert not any(a < e and d > b for a, d in s.dma_log)
    for tok in (125, 126):
        k = tok * 2 * g
        b, e, _ = s.job_log[tok]
        assert b >= s.complete[k + 1] - 1e-9 and s.issue[k + 2] >= e - 1e-9


def test_sd_check_g5_real_knife_edge_and_stage_rule_removes_it():
    t = M.sd_check_table("g5l2_real")
    late = {"sd_job_ms": 6.74, "l1_shift_ms": 1.2}          # SIM L1 ~28.7 -> measured hold L1 ~29.9 (after the 29.16 callback)
    cb, st_ = (_sched(5, sd_check_rule=r, **late)["wall_period_ms"] for r in ("rsp_callbacks", "stage_boundaries"))
    assert cb - st_ > 8.0                                    # callback rule waits for the 40.57 ms callback
    early = {"sd_job_ms": 6.74, "l1_shift_ms": -0.5}
    cb2, st2 = (_sched(5, sd_check_rule=r, **early)["wall_period_ms"] for r in ("rsp_callbacks", "stage_boundaries"))
    assert abs(cb2 - st2) < 0.6
    assert t["rsp_callbacks_ms"][-1] < t["pass0_end_ms"]


def test_sd_check_cpu_scale_explains_g5_late_branch_and_keeps_g3_g4():
    # RETRO (mechanism found in the same CDB3 g5l2 traces, no parameter refit): check points are CPU events. Mapped by
    # SIM/measured pass-0 end, the late check lands 0.43 ms before the forced pass-0-end job, as measured (40.567 vs 40.995).
    # MEASURED-PHYS sched - hold from wall medians: -0.489 ms (n=3 strict, 2026-10-22_cdb3_g5l2_sched_physical_results_v1.md).
    late = {"sd_job_ms": 6.741, "l1_shift_ms": 1.194}
    hold = M.simulate(W, "p5_sd8_hold", "steady", {"steady_gap_ms": M.STEADY_GAP_MS, "sd_job_ms": 6.741}, None, 5, 2)["wall_period_ms"]
    cpu = _sched(5, sd_check_rule="rsp_callbacks", sd_check_map="cpu_scale", **late)["wall_period_ms"]
    old = _sched(5, sd_check_rule="rsp_callbacks", **late)["wall_period_ms"]
    assert abs((cpu - hold) - (-0.489)) < 0.1 and (old - hold) < -1.5
    for g, name in ((3, "g3l2"), (4, "g4l2")):
        job = M.sd_check_table(name)["hold_job_ms"]["median"]
        a, b = (_sched(g, sd_check_rule="rsp_callbacks", sd_job_ms=job, sd_check_map=m)["wall_period_ms"] for m in ("l1_shift", "cpu_scale"))
        assert abs(a - b) < 0.05
