#!/usr/bin/env python3
"""Score CDB3 real g5l2 VI-off sessions against the frozen cdb3_vi_blank_prediction (a90e5385), same metric only.

Control = the same SOL10 real g5l2 build with the opt-in flag off (captures_g5l2_real s1/s3/s4, strict PASS, ROM e8319b67).
Two metrics, never mixed: trace wall = TOKEN_BEG periods 1-2 (score_sol10_v3_predictions_v1.session_metrics; the metric of the
frozen base 950.99), and SRAM ms_per_decoded_token. Delta = VI-off median - VI-on median per case. Host only; reads strict.json,
trace CSVs and the frozen file. Labels: per-session values MEASURED-PHYS, deltas ANALYTIC (difference of MEASURED-PHYS medians).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codesign/tools"))
from score_sol10_v3_predictions_v1 import session_metrics  # noqa: E402

FROZEN = ROOT / "codesign/graphics_interleave_v1/predictions_frozen_v1.json"
FROZEN_SHA = "a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545"
PRIV = Path("/Volumes/NVM/Tensor64-Private/working")
VI_ON = [PRIV / "heldout_x5_v6_sol10/captures_g5l2_real" / d for d in
         ("20261022T104303Z_g5l2_real_s1", "20261022T105934Z_g5l2_real_s3", "20261022T110609Z_g5l2_real_s4")]
CASES = ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")


def session(cap: Path) -> dict:
    strict = json.loads((cap / "strict.json").read_text())
    if strict.get("passed") is not True:
        raise ValueError(f"{cap.name}: not a strict PASS")
    m = session_metrics(cap)
    return {c: {"trace_wall_ms": m["cases"][c]["wall_ms"], "sram_ms_per_token": strict["cases"][c]["ms_per_decoded_token"]}
            for c in CASES}


def score(vi_off: list[Path]) -> dict:
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("frozen prediction file changed")
    pred = json.loads(FROZEN.read_text())["cdb3_vi_blank_prediction"]
    on = {c.name: session(c) for c in VI_ON}
    off = {c.name: session(c) for c in vi_off}
    med = lambda s, c, k: statistics.median(v[c][k] for v in s.values())  # noqa: E731
    rows = {}
    for c in CASES:
        rows[c] = {k: {"vi_on_median": med(on, c, k), "vi_off_median": med(off, c, k),
                       "delta_off_minus_on": med(off, c, k) - med(on, c, k),
                       "vi_on_range": max(v[c][k] for v in on.values()) - min(v[c][k] for v in on.values()),
                       "vi_off_range": max(v[c][k] for v in off.values()) - min(v[c][k] for v in off.values())}
                   for k in ("trace_wall_ms", "sram_ms_per_token")}
    lo, hi = pred["uncertainty_interval_ms"]
    hold_off = rows["p5_sd8_hold_steady"]["trace_wall_ms"]["vi_off_median"]
    d = rows["p5_sd8_hold_steady"]["trace_wall_ms"]["delta_off_minus_on"]
    return {
        "schema": "t64_cdb3_vi_off_same_metric_score_v1",
        "frozen_sha256": FROZEN_SHA,
        "n_vi_off": len(off), "n_vi_on": len(on),
        "sessions_vi_off": {k: v for k, v in off.items()}, "sessions_vi_on": {k: v for k, v in on.items()},
        "cases": rows,
        "grade": {
            "metric": "hold case trace wall (frozen base 950.99 uses this metric)",
            "absolute": {"measured_vi_off_median": hold_off, "interval": [lo, hi], "point": pred["sim_ms_token"],
                         "verdict": "HIT" if lo <= hold_off <= hi else "MISS"},
            "delta": {"measured": d, "predicted_point": pred["delta_ms_token"], "residual": d - pred["delta_ms_token"],
                      "interval_from_absolute": [lo - pred["base_ms"], hi - pred["base_ms"]],
                      "sign_correct": (d < 0) == (pred["delta_ms_token"] < 0)},
        },
        "labels": "per-session MEASURED-PHYS; medians/deltas ANALYTIC; prediction SIM (a90e5385)",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    doc = score(a.captures)
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    if a.out:
        with a.out.open("x") as f:
            f.write(text)
    for c, r in doc["cases"].items():
        for k, v in r.items():
            print(f"{c:22s} {k:18s} on {v['vi_on_median']:.3f} off {v['vi_off_median']:.3f} delta {v['delta_off_minus_on']:+.3f} "
                  f"(ranges on {v['vi_on_range']:.3f} off {v['vi_off_range']:.3f})")
    print(json.dumps(doc["grade"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
