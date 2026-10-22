#!/usr/bin/env python3
"""Frozen SIM prediction for CDB3 (g5l2, real Engram v2) p5_sd8_sched_steady, written before any session of that ROM.

SIM = x5v6_phase_model_v3.py check-point rules (02bf3f1). Per-build inputs are MEASURED-PHYS from the SOL11 real g5l2 hold
captures (sd_check_points_v1.json: pass-0 check points, hold L1 completion, hold SD job). Rule 'rsp_callbacks' is the merged
SOL10 ROM (sd check after each rspq_wait); 'stage_boundaries' is the proposed ROM patch (also check at each STAGE_BEG), not built.

The held load's PI completion (L1) lands 0.1-0.9 ms from the 29.16 ms RSP callback, and that offset moved by -0.733 / -0.921 ms
(MEASURED-PHYS hold L1, 09:56 x5v6 ROMs -> SOL10 ROMs, g3l2 / g4l2) between builds, more than the SIM's own L1 error allows it to
resolve. So the SIM is swept over an L1 build shift `delta` and the callback rule is predicted as two branches with a probability.

Primary scored metric: the paired same-session delta = sched wall - hold wall (both cases are in the ROM), which removes the
~1 ms build-layout offset seen between builds (SOL11 p5_steady real vs standin, MEASURED-PHYS).
"""
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5v6_phase_model_v3 as M

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "benchmarks/n64/heldout_x5_v6/cdb3_g5l2_sched_v4_sim_predictions.json"
G, LOOPS, TABLE = 5, 2, "g5l2_real"
HOLD_ANCHOR_MS = 950.990          # MEASURED-PHYS CDB3 real g5l2 hold wall, median of 2 strict sessions (SOL11 note)
L1_BUILD_SHIFTS_MS = (-0.733, -0.921)   # MEASURED-PHYS: hold L1 29.474 -> 28.741 (g3l2), 29.700 -> 28.779 (g4l2)
RETRO_DELTA_ERR_MS = (0.402, 0.099)     # SIM - measured sched-hold delta, g3l2 / g4l2 retro-check on hold-only inputs (02bf3f1)
EARLY_SPLIT_MS = 35.0             # a reason-1 job before this point (measured frame) is the early branch (next check 40.57)
ROM_REASON = {0: 3}               # SIM reason 0 (token-start job, PI idle) is logged by the ROM as 3 (tokstart_idle); SOL10 j=0 = 3 x 6
GRID = [round(-1.4 + 0.05 * i, 2) for i in range(37)]      # delta -1.40 .. +0.40 ms


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(policy: str, o: dict) -> dict:
    return M.simulate("f1344", policy, "steady", {"steady_gap_ms": M.STEADY_GAP_MS, **o}, groups=G, loops=LOOPS)


def sim_l1(r: dict) -> float:
    s = r["_sim"]
    v = []
    for rec in r["tokens"][1:4]:
        jb = s.job_log[rec["pos"]][0]
        v.append(max(t - rec["t0"] for t, k, _ in s.events if k == "complete" and t <= jb))
    return statistics.median(v)


def point(rule: str, delta: float, base: dict, anchor_shift: float) -> dict:
    o = {**base, "l1_shift_ms": anchor_shift + delta}
    h, r = run("p5_sd8_hold", o), run("p5_sd8_sched", {**o, "sd_check_rule": rule})
    s = r["_sim"]
    jobs = [s.job_log[x["pos"]] for x in r["tokens"]]
    start = statistics.median(b - x["t0"] + o["l1_shift_ms"] for (b, _, _), x in zip(jobs[1:3], r["tokens"][1:3]))
    return {"delta_l1_ms": delta, "sched_minus_hold_ms": round(r["wall_period_ms"] - h["wall_period_ms"], 3),
            "sched_wall_sim_ms": round(r["wall_period_ms"], 3), "hold_wall_sim_ms": round(h["wall_period_ms"], 3),
            "job_start_ms_measured_frame": round(start, 3), "branch": "early" if start < EARLY_SPLIT_MS else "late",
            "job_reasons_timed": [ROM_REASON.get(s.job_log[x["pos"]][2], s.job_log[x["pos"]][2]) for x in r["tokens"]],
            "deadline_hits_timed": [x["deadline_hits"] for x in r["tokens"]],
            "sd_pi_overlap_events": sum(1 for a, b, _ in s.job_log for c, d in s.dma_log if a < d and b > c)}


def make() -> dict:
    tab = M.sd_check_table(TABLE)
    base = {"sd_job_ms": tab["hold_job_ms"]["median"]}
    anchor_shift = tab["hold_L1_ms"]["median"] - sim_l1(run("p5_sd8_hold", base))
    half = round(max(0.5, 2 * max(RETRO_DELTA_ERR_MS)), 3)
    lo_w, hi_w = min(L1_BUILD_SHIFTS_MS) - 0.2, max(L1_BUILD_SHIFTS_MS) + 0.2
    expected = round(statistics.mean(L1_BUILD_SHIFTS_MS), 3)
    rules = {}
    for rule in ("rsp_callbacks", "stage_boundaries"):
        sweep = [point(rule, d, base, anchor_shift) for d in GRID]
        window = [p for p in sweep if lo_w <= p["delta_l1_ms"] <= hi_w]
        branches = {}
        for name in ("early", "late"):
            pts = [p for p in window if p["branch"] == name]
            if pts:
                d = statistics.median(p["sched_minus_hold_ms"] for p in pts)
                branches[name] = {"sched_minus_hold_ms": {"point": round(d, 3), "interval80": [round(d - half, 3), round(d + half, 3)]},
                                  "sched_wall_ms": {"point": round(HOLD_ANCHOR_MS + d, 3),
                                                    "interval80": [round(HOLD_ANCHOR_MS + d - half - 1.0, 3),
                                                                   round(HOLD_ANCHOR_MS + d + half + 1.0, 3)]},
                                  "job_reasons_timed": pts[0]["job_reasons_timed"], "deadline_hits_timed": pts[0]["deadline_hits_timed"],
                                  "sd_pi_overlap_events": max(p["sd_pi_overlap_events"] for p in pts)}
        rules[rule] = {"p_early": round(sum(p["branch"] == "early" for p in window) / len(window), 3),
                       "at_expected_delta": next(p for p in sweep if abs(p["delta_l1_ms"] - expected) < 0.026),
                       "branches": branches, "sweep": sweep}
    files = ["codesign/tools/x5v6_phase_model_v3.py", "codesign/tools/cdb3_g5l2_sd_sched_predict_v1.py",
             "benchmarks/n64/heldout_x5_v6/sd_check_points_v1.json"]
    return {"schema": "tensor64.cdb3_g5l2_sched.v4_sim_frozen.v1", "label": "SIM",
            "rom": "x5v6 g5l2 --engram real at the SOL10-merged sources (cases p5_steady, p5_sd8_hold_steady, p5_sd8_sched_steady)",
            "inputs": {"check_table": TABLE, "hold_job_ms": tab["hold_job_ms"], "hold_L1_ms": tab["hold_L1_ms"],
                       "hold_anchor_wall_ms": HOLD_ANCHOR_MS, "l1_build_shifts_ms": L1_BUILD_SHIFTS_MS,
                       "anchor_l1_shift_ms": round(anchor_shift, 3), "delta_window_ms": [round(lo_w, 3), round(hi_w, 3)],
                       "expected_delta_ms": expected, "labels": "inputs MEASURED-PHYS; uniform delta window = ANALYTIC assumption"},
            "uncertainty": {"sched_minus_hold_half_ms": half, "basis": "2 x max retro-check delta error (g3l2/g4l2, hold-only inputs)",
                            "absolute_wall_extra_ms": 1.0, "absolute_basis": "build-layout offset between builds (SOL11 MEASURED-PHYS)",
                            "caveat": "engineering 80% target envelope; empirical coverage not established"},
            "scoring": {"primary": "per strict-PASS session: sched wall - hold wall (wall = TOKEN_BEG period, mean of periods 1-2); "
                                   "median over sessions; HIT if inside the interval of the branch the console lands in",
                        "branch_rule": f"early if the median reason-1 SD_JOB_BEG of timed tokens 1-3 is < {EARLY_SPLIT_MS} ms after TOKEN_BEG",
                        "branch_probability": "Brier score on rules.rsp_callbacks.p_early",
                        "secondary": "absolute sched wall vs sched_wall_ms interval; job reasons; deadline hits; SD/PI overlap 0",
                        "stage_boundaries": "not built; scored only if that ROM patch is built later, with this file"},
            "sources_sha256": {f: sha(ROOT / f) for f in files}, "rules": rules}


if __name__ == "__main__":
    text = json.dumps(make(), sort_keys=True, indent=1) + "\n"
    if "--check" in sys.argv:
        ok = DEST.read_text() == text
        print("regenerated identical:", ok)
        sys.exit(0 if ok else 1)
    DEST.write_text(text)
    print("wrote", DEST, "sha256", hashlib.sha256(text.encode()).hexdigest())
