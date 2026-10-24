#!/usr/bin/env python3
"""Score a rotated paired x5v6 console batch against a frozen event-sim prediction (t64-codesign, 2026-10-22).

Wall ms/token = TOKEN_BEG periods 1-2 and 2-3 (`score_sol10_v3_predictions_v1.session_metrics`), per case, median over
strict-PASS sessions; paired delta = per-round (B - A) wall, median over rounds. Gates come from the frozen file:
paired delta |SIM - MEASURED| <= 10% of |MEASURED| (p5, hold; sched report-only), B hold wall within 1%, A hold wall within
`--ctrl-tol` (shape: 0.5%; pifast: report-only).

Usage: score_paired_batch_v1.py --index BATCH.jsonl --a LABELPREFIX --b LABELPREFIX --frozen FROZEN.json --kind shape|pifast|overlap
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_sol10_v3_predictions_v1 import session_metrics  # noqa: E402

CASES = ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")


def frozen_points(fz: dict, kind: str) -> dict:
    """-> {case: (A wall, B wall, B - A)} from the frozen SIM file."""
    out = {}
    for case in CASES:
        # Some freezes (A2 fast PI) preregister only p5 and hold. Do not
        # manufacture a scheduled-SD prediction when reporting those runs.
        if kind == "pifast" and case not in fz["forecast"]:
            if case == "p5_sd8_sched_steady":
                continue
            raise ValueError(f"missing required frozen case: {case}")
        if kind == "shape":
            a, b = (fz["forecast"][n][case]["wall_ms_per_token"] for n in ("g5l2", "g4l3"))
        elif kind == "overlap":
            # Overlap freeze (cb26f2f3): forecast[case] is the overlap ROM alone; its stated deltas are against the
            # MEASURED fv3 control, so A = that measured baseline and B - A reproduces the freeze's own delta.
            a, b = fz["baseline_MEASURED_PHYS_fast_v3"][case], fz["forecast"][case]["wall_ms_per_token"]
        else:
            a, b = (fz["forecast"][case][n]["wall_ms_per_token"] for n in ("ctrl", "fast"))
        out[case] = (a, b, b - a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--a", required=True, help="label prefix of the control ROM (e.g. ctrl)")
    ap.add_argument("--b", required=True, help="label prefix of the test ROM (e.g. g4l3, fast)")
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--kind", choices=("shape", "pifast", "overlap"), required=True)
    ap.add_argument("--ctrl-tol", type=float, default=None, help="relative tolerance for the control hold wall (None = report)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    recs = [json.loads(x) for x in a.index.read_text().splitlines() if x.strip()]
    sess = {}
    for r in recs:
        if r.get("strict_passed"):
            sess[r["label"]] = session_metrics(Path(r["capture"]))
    rounds = sorted({lab.split("_r")[1] for lab in sess if lab.startswith((a.a + "_r", a.b + "_r"))})
    pairs = [(sess.get(f"{a.a}_r{n}"), sess.get(f"{a.b}_r{n}")) for n in rounds]
    pairs = [(x, y) for x, y in pairs if x and y]
    fz = json.loads(a.frozen.read_text())
    pred = frozen_points(fz, a.kind)
    out = {"index": str(a.index), "frozen": str(a.frozen), "rounds_paired": len(pairs), "cases": {}}
    for case in pred:
        wa = [s["cases"][case]["wall_ms"] for lab, s in sess.items() if lab.startswith(a.a + "_r")]
        wb = [s["cases"][case]["wall_ms"] for lab, s in sess.items() if lab.startswith(a.b + "_r")]
        d = [y["cases"][case]["wall_ms"] - x["cases"][case]["wall_ms"] for x, y in pairs]
        ma, mb, md = statistics.median(wa), statistics.median(wb), statistics.median(d)
        pa, pb, pd = pred[case]
        c = {"A_wall_ms": ma, "B_wall_ms": mb, "A_all": wa, "B_all": wb, "paired_delta_ms": md, "paired_all": d,
             "SIM_A": pa, "SIM_B": pb, "SIM_delta": pd, "delta_err_ms": pd - md,
             "delta_err_frac": (pd - md) / abs(md) if md else None,
             "B_wall_err_frac": (pb - mb) / mb, "A_wall_err_frac": (pa - ma) / ma}
        if case != "p5_sd8_sched_steady":
            c["delta_verdict"] = "PASS" if abs(pd - md) <= 0.10 * abs(md) else "FAIL"
        if case == "p5_sd8_hold_steady":
            c["B_hold_verdict"] = "PASS" if abs(c["B_wall_err_frac"]) <= 0.01 else "FAIL"
            if a.ctrl_tol is not None:
                c["A_hold_verdict"] = "PASS" if abs(c["A_wall_err_frac"]) <= a.ctrl_tol else "FAIL"
        c["rdram_highwater_bytes_B"] = max(s["cases"][case]["rdram_highwater_bytes"] for lab, s in sess.items()
                                           if lab.startswith(a.b + "_r"))
        out["cases"][case] = c
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.json:
        a.json.write_text(text + "\n")
    for case, c in out["cases"].items():
        print(f"{case}: A {c['A_wall_ms']:.3f} (SIM {c['SIM_A']:.3f}) B {c['B_wall_ms']:.3f} (SIM {c['SIM_B']:.3f}) "
              f"delta {c['paired_delta_ms']:+.3f} vs SIM {c['SIM_delta']:+.3f} err {c['delta_err_ms']:+.3f} "
              f"{c.get('delta_verdict', 'report')} B_hold {c.get('B_hold_verdict', '-')} A_hold {c.get('A_hold_verdict', '-')}")
    print("rounds paired:", len(pairs), "sessions:", sorted(sess))
    return 0


if __name__ == "__main__":
    sys.exit(main())
