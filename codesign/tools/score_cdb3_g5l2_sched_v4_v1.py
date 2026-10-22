#!/usr/bin/env python3
"""Score CDB3 g5l2 real-Engram SOL10-ROM captures against the frozen v4 SIM file (b862e6f,
benchmarks/n64/heldout_x5_v6/cdb3_g5l2_sched_v4_sim_predictions.json, sha256 ccf3dffd...736b).

Per the file's scoring block: per strict-PASS session, sched wall - hold wall (TOKEN_BEG periods 1-2, the SOL10 rule via
score_sol10_v3_predictions_v1.session_metrics); median over sessions; the branch is early if the median reason-1 SD_JOB_BEG
of timed tokens 1-3 is < 35 ms after TOKEN_BEG; HIT = inside that branch's interval; Brier on p_early. Host only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_sol10_v3_predictions_v1 import SCHED, session_metrics  # noqa: E402
from score_x5v6_predictions_v1 import TPS, read_trace  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "benchmarks/n64/heldout_x5_v6/cdb3_g5l2_sched_v4_sim_predictions.json"


def job_start_ms(cap: Path, case: str) -> dict:
    """Median reason-1 SD_JOB_BEG and the held load's completion (last PI_COMPLETE before it), ms after TOKEN_BEG, tokens 1-3."""
    rows = read_trace(cap / "trace" / f"{case}.csv")
    toks = [int(r["t_ticks"]) for r in rows if r["type"] == "TOKEN_BEG"]
    js, l1 = [], []
    for i in (1, 2, 3):
        t0, t1 = toks[i], (toks[i + 1] if i + 1 < len(toks) else 1 << 62)
        jb = [int(r["t_ticks"]) for r in rows if r["type"] == "SD_JOB_BEG" and t0 <= int(r["t_ticks"]) < t1]
        if not jb:
            continue
        pc = [int(r["t_ticks"]) for r in rows if r["type"] == "PI_COMPLETE" and t0 <= int(r["t_ticks"]) < jb[0]]
        js.append((jb[0] - t0) * 1000.0 / TPS)
        if pc:
            l1.append((pc[-1] - t0) * 1000.0 / TPS)
    return {"job_start_ms": statistics.median(js), "l1_ms": statistics.median(l1) if l1 else None}


def score(caps: list[Path]) -> dict:
    frozen = json.loads(FROZEN.read_text())
    rule = frozen["rules"]["rsp_callbacks"]
    sess = []
    for c in caps:
        m = session_metrics(c)
        m["sched_phase"] = job_start_ms(c, SCHED)
        m["hold_phase"] = job_start_ms(c, "p5_sd8_hold_steady")
        m["sched_minus_hold_ms"] = m["cases"][SCHED]["wall_ms"] - m["cases"]["p5_sd8_hold_steady"]["wall_ms"]
        sess.append(m)
    med = lambda f: statistics.median(f(s) for s in sess)  # noqa: E731
    delta = med(lambda s: s["sched_minus_hold_ms"])
    start = med(lambda s: s["sched_phase"]["job_start_ms"])
    branch = "early" if start < 35.0 else "late"
    pred = rule["branches"][branch]
    iv, wiv = pred["sched_minus_hold_ms"]["interval80"], pred["sched_wall_ms"]["interval80"]
    wall = med(lambda s: s["cases"][SCHED]["wall_ms"])
    reasons = [s["cases"][SCHED]["job_reasons"] for s in sess]
    hits = [s["cases"][SCHED]["deadline_hits"] for s in sess]
    overl = sum(s["cases"][SCHED]["sd_pi_overlaps"] for s in sess)
    p = rule["p_early"]
    return {"schema": "tensor64.cdb3_g5l2_sched.v4_score.v1", "label": "MEASURED-PHYS vs SIM",
            "frozen": str(FROZEN.relative_to(ROOT)), "n_sessions": len(sess), "sessions": sess,
            "branch": branch, "sched_job_start_ms_median": start,
            "hold_l1_ms_median": med(lambda s: s["hold_phase"]["l1_ms"]),
            "sched_minus_hold_ms": {"measured": delta, "predicted": pred["sched_minus_hold_ms"], "verdict": "HIT" if iv[0] <= delta <= iv[1] else "MISS",
                                    "residual_ms": delta - pred["sched_minus_hold_ms"]["point"]},
            "sched_wall_ms": {"measured": wall, "predicted": pred["sched_wall_ms"], "verdict": "HIT" if wiv[0] <= wall <= wiv[1] else "MISS"},
            "hold_wall_ms_median": med(lambda s: s["cases"]["p5_sd8_hold_steady"]["wall_ms"]),
            "job_reasons": {"measured": reasons, "predicted": pred["job_reasons_timed"],
                            "verdict": "HIT" if all(r == pred["job_reasons_timed"] for r in reasons) else "MISS"},
            "deadline_hits": {"measured": hits, "predicted": pred["deadline_hits_timed"],
                              "verdict": "HIT" if all(h == pred["deadline_hits_timed"] for h in hits) else "MISS"},
            "sd_pi_overlaps": {"measured": overl, "predicted": 0, "verdict": "HIT" if overl == 0 else "MISS"},
            "brier_p_early": round((p - (1.0 if branch == "early" else 0.0)) ** 2, 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = score(a.captures)
    text = json.dumps(res, indent=1, sort_keys=True) + "\n"
    if a.out:
        a.out.write_text(text)
    for k in ("branch", "sched_job_start_ms_median", "hold_l1_ms_median", "sched_minus_hold_ms", "sched_wall_ms", "hold_wall_ms_median",
              "job_reasons", "deadline_hits", "sd_pi_overlaps", "brier_p_early"):
        print(k, json.dumps(res[k]))
