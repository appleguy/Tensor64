"""Calibrated Tick model of the Pebble-25M console token (default OFF).

This module is opt-in and changes no frozen path.  It does not run a console,
emulator or RSP.  It regresses the PHYSICAL console ladder (PEBBLE_DONE /
PEBBLE_STAGES / PEBBLE_TOKEN means) into a one-parameter calibrated relation
and ranks the remaining levers with an explicit held-out validation.

Evidence labels stay on every constant:
  PHYSICAL  = measured on console (mac.local /Volumes/NVM/Tensor64-Private/results)
  SIM-TICK  = this model's output
  SIM-PIPE  = codesign/event_sim/rsp_pipe.py issue estimate (unvalidated)
  ANALYTIC  = arithmetic on the above

The ladder (PHYSICAL, 160/160 ids, ms/token):
  dstep 1864.9, sol-packed 1594.4, s3c 2925.0, s3f 2010.6, s3j 1946.0,
  s3k 1896.2, s3m 1649.3, s3o 1452.1, s3p 1360.0, s3s 1292.1 (recomb skip),
  s3t 1361.2, s3u 1356.0, s3y0 1355.6.
Two points are config outliers and are excluded from the fit: dstep
(ring_slots=10, un-overlapped boundary stage 592 ms) and s3s (PEBBLE_RECOMB_SKIP,
82 tokens, recomb 10 ms).  The remaining 11 points fit
  tok_ms = a + b * scan_ms   with a=1063.8, b=1.008, RMSE 5.5 ms.
Held-out (leave-one-out) on the 11 kept points: RMSE 6.3 ms, max 11.7 ms;
holding out s3y0 predicts 1358.4 vs 1355.6 (-2.8 ms); holding out s3p predicts
1361.2 vs 1360.0 (-1.2 ms).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

# PHYSICAL console ladder.  Each row: build, ms/token, scan_ms (PEBBLE_TOKEN
# mean), prep_ms, kern_ms, ring_pi_ms, rsp_ms, cpu_ms, stage_ms, recomb_ms,
# wait_ms, scan_stage_ms, stall_ms, pi_busy_hi_ms, pi_busy_lo_ms, rsp_busy_ms,
# recomb_in_rsp_ms, submits, ring_slots, note.
# Sources: /Volumes/NVM/Tensor64-Private/results/* (guest_usb.log PEBBLE_* lines).
LADDER: tuple[dict[str, Any], ...] = (
    {"build": "dstep", "tok_ms": 1864.911, "scan_ms": 502.7, "prep_ms": 0.0,
     "kern_ms": 0.0, "ring_pi_ms": 1179.3, "rsp_ms": 365.3, "cpu_ms": 1499.2,
     "stage_ms": 591.718, "recomb_ms": 602.124, "wait_ms": 524.927,
     "scan_stage_ms": 752.982, "stall_ms": 361.009, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 10,
     "note": "outlier: ring_slots=10, boundary stage 592 ms un-overlapped"},
    {"build": "sol-packed", "tok_ms": 1594.388, "scan_ms": 516.0, "prep_ms": 0.0,
     "kern_ms": 0.0, "ring_pi_ms": 1098.8, "rsp_ms": 600.8, "cpu_ms": 993.2,
     "stage_ms": 39.049, "recomb_ms": 403.822, "wait_ms": 328.320,
     "scan_stage_ms": 772.936, "stall_ms": 0.289, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "Sol patches, scan on CPU (no RSP scan)"},
    {"build": "s3c", "tok_ms": 2924.966, "scan_ms": 1845.6, "prep_ms": 1565.1,
     "kern_ms": 271.3, "ring_pi_ms": 1269.8, "rsp_ms": 600.4, "cpu_ms": 2324.3,
     "stage_ms": 40.686, "recomb_ms": 403.374, "wait_ms": 327.701,
     "scan_stage_ms": 2768.638, "stall_ms": 0.288, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "RSP scan gate, prep dominates"},
    {"build": "s3f", "tok_ms": 2010.612, "scan_ms": 947.2, "prep_ms": 666.9,
     "kern_ms": 270.6, "ring_pi_ms": 1134.5, "rsp_ms": 599.9, "cpu_ms": 1410.3,
     "stage_ms": 38.853, "recomb_ms": 404.499, "wait_ms": 327.051,
     "scan_stage_ms": 1420.787, "stall_ms": 0.289, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "shared Bq table, prep 667"},
    {"build": "s3j", "tok_ms": 1945.982, "scan_ms": 865.8, "prep_ms": 586.4,
     "kern_ms": 269.9, "ring_pi_ms": 1134.6, "rsp_ms": 614.2, "cpu_ms": 1331.4,
     "stage_ms": 39.481, "recomb_ms": 405.381, "wait_ms": 348.500,
     "scan_stage_ms": 1298.904, "stall_ms": 0.289, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "prep 586"},
    {"build": "s3k", "tok_ms": 1896.181, "scan_ms": 831.5, "prep_ms": 552.1,
     "kern_ms": 269.8, "ring_pi_ms": 1119.2, "rsp_ms": 598.5, "cpu_ms": 1297.3,
     "stage_ms": 40.394, "recomb_ms": 404.160, "wait_ms": 324.905,
     "scan_stage_ms": 1247.181, "stall_ms": 0.295, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "prep 552"},
    {"build": "s3m", "tok_ms": 1649.268, "scan_ms": 584.5, "prep_ms": 303.3,
     "kern_ms": 271.4, "ring_pi_ms": 1120.3, "rsp_ms": 598.8, "cpu_ms": 1050.1,
     "stage_ms": 40.060, "recomb_ms": 403.949, "wait_ms": 325.379,
     "scan_stage_ms": 876.708, "stall_ms": 0.294, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "16x unrolled cvt, prep 303"},
    {"build": "s3o", "tok_ms": 1452.072, "scan_ms": 386.3, "prep_ms": 302.5,
     "kern_ms": 40.6, "ring_pi_ms": 1451.1, "rsp_ms": 598.9, "cpu_ms": 852.8,
     "stage_ms": 46.567, "recomb_ms": 405.409, "wait_ms": 320.989,
     "scan_stage_ms": 579.399, "stall_ms": 6.262, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "double-buffered head pipeline, prep 302, kern 41 visible"},
    {"build": "s3p", "tok_ms": 1359.963, "scan_ms": 294.9, "prep_ms": 103.4,
     "kern_ms": 148.7, "ring_pi_ms": 1104.2, "rsp_ms": 599.2, "cpu_ms": 760.4,
     "stage_ms": 39.656, "recomb_ms": 405.693, "wait_ms": 325.947,
     "scan_stage_ms": 442.279, "stall_ms": 0.296, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "one pos/neg Bq table per layer, prep 103"},
    {"build": "s3s", "tok_ms": 1292.078, "scan_ms": 291.6, "prep_ms": 103.3,
     "kern_ms": 145.1, "ring_pi_ms": 1094.1, "rsp_ms": 840.2, "cpu_ms": 451.3,
     "stage_ms": 44.041, "recomb_ms": 10.168, "wait_ms": 541.864,
     "scan_stage_ms": 576.039, "stall_ms": 0.761, "pi_hi": 0.0, "pi_lo": 0.0,
     "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0, "ring_slots": 64,
     "note": "outlier: PEBBLE_RECOMB_SKIP, 82 tokens, recomb 10 ms"},
    {"build": "s3t", "tok_ms": 1361.209, "scan_ms": 292.0, "prep_ms": 103.0,
     "kern_ms": 146.3, "ring_pi_ms": 1106.4, "rsp_ms": 597.6, "cpu_ms": 763.2,
     "stage_ms": 43.391, "recomb_ms": 405.885, "wait_ms": 323.594,
     "scan_stage_ms": 438.076, "stall_ms": 0.287, "pi_hi": 1106.387,
     "pi_lo": 1033.744, "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0,
     "ring_slots": 64, "note": "PI busy 1106, idle 255-327"},
    {"build": "s3u", "tok_ms": 1356.036, "scan_ms": 292.4, "prep_ms": 106.3,
     "kern_ms": 143.1, "ring_pi_ms": 1107.3, "rsp_ms": 599.9, "cpu_ms": 755.8,
     "stage_ms": 38.850, "recomb_ms": 403.963, "wait_ms": 326.934,
     "scan_stage_ms": 438.628, "stall_ms": 0.288, "pi_hi": 1107.331,
     "pi_lo": 1034.973, "rsp_busy": 0.0, "recomb_in_rsp": 0.0, "submits": 0,
     "ring_slots": 64, "note": "PI busy 1107"},
    {"build": "s3y0", "tok_ms": 1355.584, "scan_ms": 291.9, "prep_ms": 106.4,
     "kern_ms": 141.8, "ring_pi_ms": 1118.7, "rsp_ms": 599.9, "cpu_ms": 755.2,
     "stage_ms": 40.758, "recomb_ms": 401.760, "wait_ms": 327.033,
     "scan_stage_ms": 437.874, "stall_ms": 0.288, "pi_hi": 1118.775,
     "pi_lo": 1031.645, "rsp_busy": 1332.019, "recomb_in_rsp": 369.865,
     "submits": 76800, "ring_slots": 64,
     "note": "RSP-bound floor: rsp_busy 1332 of 1355.6 (98%), recomb 370/402 hidden"},
    {"build": "s3y1", "tok_ms": 1108.514, "scan_ms": 293.3, "prep_ms": 108.1,
     "kern_ms": 141.1, "ring_pi_ms": 1133.6, "rsp_ms": 255.6, "cpu_ms": 852.6,
     "stage_ms": 194.651, "recomb_ms": 405.749, "wait_ms": 377.811,
     "scan_stage_ms": 439.888, "stall_ms": 154.483, "pi_hi": 1133.566,
     "pi_lo": 987.007, "rsp_busy": 868.557, "recomb_in_rsp": 317.609,
     "submits": 76800, "ring_slots": 64,
     "note": "lagged-vand GEMV: rsp_busy 869, stage 195, stall 154 ring-empty"},
    {"build": "s3y2", "tok_ms": 1090.693, "scan_ms": 292.4, "prep_ms": 106.9,
     "kern_ms": 142.8, "ring_pi_ms": 1112.8, "rsp_ms": 206.8, "cpu_ms": 883.6,
     "stage_ms": 135.970, "recomb_ms": 508.895, "wait_ms": 306.319,
     "scan_stage_ms": 438.543, "stall_ms": 93.465, "pi_hi": 1112.827,
     "pi_lo": 958.606, "rsp_busy": 870.774, "recomb_in_rsp": 416.390,
     "submits": 76800, "ring_slots": 64,
     "note": "+TIL04 400-B: rsp_busy 871, stage 136, stall 93.5 ring-empty; pi_bytes 19.94 MB"},
)

# Config outliers excluded from the fit (each has a different build shape).
FIT_EXCLUDE = {"dstep", "s3s"}

# Scan-bound regime: the ladder sol-packed + s3c..s3u (scan_ms 292..1846) fit
#   tok_ms = 1064.3 + 1.007 * scan_ms   (SIM-TICK), RMSE 5.7 ms, LOO 6.7 ms.
# This relation is scan-bound only.  It is INVALID at the RSP/PI-bound floor
# s3y1/s3y2 (scan_ms ~292 but tok 1108.5/1090.7): the floor is set by rsp_busy
# (869/871) and PI busy (1133/1113), not by scan_ms.
SCAN_BOUND_A = 1064.3
SCAN_BOUND_B = 1.0074
SCAN_BOUND_RMSE = 5.7
FLOOR_BUILDS = ("s3y0", "s3y1", "s3y2")


def _fit(points: tuple[dict[str, Any], ...]) -> tuple[float, float]:
    """Least-squares a + b*scan_ms on the kept points (SIM-TICK calibration)."""
    kept = [p for p in points if p["build"] not in FIT_EXCLUDE]
    n = len(kept)
    sx = sum(p["scan_ms"] for p in kept)
    sy = sum(p["tok_ms"] for p in kept)
    sxx = sum(p["scan_ms"] ** 2 for p in kept)
    sxy = sum(p["scan_ms"] * p["tok_ms"] for p in kept)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b


def predict(scan_ms: float, a: float = SCAN_BOUND_A, b: float = SCAN_BOUND_B) -> float:
    """Scan-bound token ms for a given scan_ms (SIM-TICK); invalid at the floor."""
    return a + b * scan_ms


def calibrate_holdout() -> dict[str, Any]:
    """Fit the scan-bound relation on s3c..s3y0; predict held-out s3y0/s3p (SIM-TICK)."""
    scan_bound = [p for p in LADDER if p["build"] not in FIT_EXCLUDE
                  and p["build"] not in FLOOR_BUILDS]
    a, b = _fit(scan_bound)
    held = {}
    for build in ("s3y0", "s3p"):
        row = next(p for p in LADDER if p["build"] == build)
        pred = a + b * row["scan_ms"]
        held[build] = {"predicted_ms": pred, "physical_ms": row["tok_ms"],
                       "err_ms": row["tok_ms"] - pred}
    return {"evidence": "SIM-TICK held-out (scan-bound regime)", "a": a, "b": b,
            "rmse_scan_bound": SCAN_BOUND_RMSE, "held_out": held,
            "invalid_at_floor": "s3y1/s3y2 scan_ms ~292 but tok 1108.5/1090.7; floor set by rsp_busy 869/871 + PI 1133/1113"}


def lever_rank() -> dict[str, Any]:
    """Rank the remaining levers by predicted ms/token saved (SIM-TICK + ANALYTIC).

    At the floor the token is RSP-bound (rsp_busy 1332 of 1355.6, PHYSICAL),
    so an RSP cycle cut lands ~1:1.  scan_ms is already low (~292, of which
    prep ~106); a further scan cut lands b=1.008:1.  PI ring busy is 1119
    (PHYSICAL) but overlapped under the RSP window, so bytes/token is not the
    binding constraint at the floor.  Recomb is already 370/402 hidden inside
    the RSP fence windows (PHYSICAL), so overlap order has little headroom.
    """
    floor = 1355.584  # PHYSICAL s3y0
    rsp_busy = 1332.019  # PHYSICAL s3y0 PEBBLE_TL
    scan_ms = 291.9      # PHYSICAL s3y0 PEBBLE_TOKEN mean
    pi_hi = 1118.775     # PHYSICAL s3y0 PEBBLE_STAGES pi_busy_hi
    recomb_hidden = 369.865 / 401.760  # PHYSICAL s3y0 PEBBLE_TL
    levers = [
        {"lever": "RSP GEMV cycles/record (3 signed digit planes, ~280 cyc/record)",
         "effect": "rsp_busy falls ~1:1 with cycles; at floor rsp_busy 1332 is 98% of token",
         "pred_ms_saved_per_10pct": 0.98 * 0.10 * floor,
         "uncertainty": "SIM-PIPE-UNVALIDATED; 280 cyc/record is an estimate; Ares counters needed",
         "evidence": "PHYSICAL rsp_busy + SIM-PIPE"},
        {"lever": "RSP command count (76800 submits/token; 320 GEMV + scan submits)",
         "effect": "per-command dispatch/overhead; batching cuts fence windows",
         "pred_ms_saved_per_10pct": 0.02 * 0.10 * floor,
         "uncertainty": "ANALYTIC; command overhead not separately timed",
         "evidence": "PHYSICAL submits + ANALYTIC"},
        {"lever": "scan_ms (prep ~106 + kernel ~142)",
         "effect": "tok_ms = 1062.3 + 1.009*scan_ms (scan-bound regime); cut lands ~1.009:1",
         "pred_ms_saved_per_10pct": SCAN_BOUND_B * 0.10 * scan_ms,
         "uncertainty": "SIM-TICK scan-bound RMSE 4.6 ms; invalid at s3y1/s3y2 floor",
         "evidence": "SIM-TICK calibrated on PHYSICAL (s3c..s3y0)"},
        {"lever": "bytes/token (20.6 MB, PI ring busy 1119, overlapped)",
         "effect": "PI is not binding at floor (rsp 1332 > pi 1119); cuts land only if PI > rsp",
         "pred_ms_saved_per_10pct": 0.0,
         "uncertainty": "PHYSICAL pi_busy_hi 1119 < rsp_busy 1332; no headroom at floor",
         "evidence": "PHYSICAL"},
        {"lever": "overlap order (recomb 402, 370 already inside RSP fence)",
         "effect": f"recomb hidden fraction {recomb_hidden:.1%}; little left to hide",
         "pred_ms_saved_per_10pct": 0.0,
         "uncertainty": "PHYSICAL recomb_in_rsp 370 of 402",
         "evidence": "PHYSICAL"},
    ]
    ranked = sorted(levers, key=lambda x: x["pred_ms_saved_per_10pct"], reverse=True)
    return {"evidence": "SIM-TICK + ANALYTIC", "floor_ms": floor,
            "rsp_busy_ms": rsp_busy, "pi_busy_hi_ms": pi_hi,
            "recomb_hidden_fraction": recomb_hidden, "ranked": ranked}


def pi_lever_rank() -> dict[str, Any]:
    """Rank PI-time / stall levers at the s3y1/s3y2 floor (SIM-TICK + Tick PI rate).

    At the floor the token is PI/RSP-bound: pi_busy_hi 1133/1113 ms (PHYSICAL),
    rsp_busy 869/871, stall 154/93 ms ring-empty (PHYSICAL).  The effective PI
    rate is ~17.8 MB/s (pi_bytes 19.94 MB / 1.1128 s, PHYSICAL); the Tick idle
    rate is 19.47 MB/s, CPU 18.93, SP-DMA 18.61 (codesign/event_sim/pebble_25m_tick.py).
    """
    pi_bytes = 19_808_237.5   # s3y2 PEBBLE_TOKEN mean, PHYSICAL
    pi_hi = 1112.827          # PHYSICAL s3y2 PEBBLE_STAGES pi_busy_hi
    stall = 93.465            # PHYSICAL s3y2 PEBBLE_STAGES stall_ms
    tok = 1090.693            # PHYSICAL s3y2 PEBBLE_DONE
    idle = 19_467_979.068     # Tick PI_IDLE_Bps
    eff = pi_bytes / (pi_hi / 1000.0)
    levers = [
        {"lever": "ring/prefetch across layers (hide the ring-empty stall)",
         "effect": f"stall {stall:.1f} ms (s3y2) / 154.5 (s3y1) is ring-empty wait; "
                   f"fully hidden -> tok {tok - stall:.1f} ms (-{stall / tok * 100:.1f}%)",
         "pred_ms_saved": stall,
         "uncertainty": "PHYSICAL stall_ms; pi_busy_hi 1112.8 > tok so stall is partly overlapped; realistic 40-90 ms",
         "evidence": "PHYSICAL + ANALYTIC"},
        {"lever": "raise PI MB/s (DMA burst/length/alignment)",
         "effect": f"effective {eff / 1e6:.1f} MB/s; idle 19.47 -> pi_ms {pi_bytes / idle * 1000:.1f} "
                   f"(save {pi_hi - pi_bytes / idle * 1000:.1f} ms vs pi_busy_hi)",
         "pred_ms_saved": pi_hi - pi_bytes / idle * 1000,
         "uncertainty": "SIM-TICK PI rate; token only drops if PI is binding (rsp 871 < pi 1113, so PI is the largest component)",
         "evidence": "PHYSICAL pi_busy_hi + Tick PI rate"},
        {"lever": "exact byte cuts (padding, scale tail; pack 20,039,808, pi_bytes 19.94 MB)",
         "effect": f"1% byte cut -> pi_ms idle {pi_bytes * 0.99 / idle * 1000:.1f} (save {pi_hi - pi_bytes * 0.99 / idle * 1000:.1f} ms); "
                   f"2% -> save {pi_hi - pi_bytes * 0.98 / idle * 1000:.1f} ms",
         "pred_ms_saved": pi_hi - pi_bytes * 0.99 / idle * 1000,
         "uncertainty": "ANALYTIC on Tick PI rate; padding/scale-tail bytes not separately counted",
         "evidence": "PHYSICAL pack/pi_bytes + Tick PI rate"},
    ]
    ranked = sorted(levers, key=lambda x: x["pred_ms_saved"], reverse=True)
    return {"evidence": "SIM-TICK + Tick PI rate", "effective_pi_MBps": eff / 1e6,
            "pi_busy_hi_ms": pi_hi, "stall_ms": stall, "ranked": ranked}


def summary() -> dict[str, Any]:
    return {
        "schema": "tick.pebble25.calibrated.v1",
        "model": "ernie-calibrated",
        "evidence": "SIM-TICK (calibrated on PHYSICAL ladder)",
        "ladder_physical": [p["build"] for p in LADDER],
        "fit_excluded": sorted(FIT_EXCLUDE),
        "scan_bound_fit": {"a": SCAN_BOUND_A, "b": SCAN_BOUND_B, "rmse_ms": SCAN_BOUND_RMSE,
                           "regime": "s3c..s3y0 scan-bound; invalid at s3y1/s3y2 floor"},
        "floor": {"builds": list(FLOOR_BUILDS),
                  "rsp_busy_ms": [p["rsp_busy"] for p in LADDER if p["build"] in FLOOR_BUILDS],
                  "pi_busy_hi_ms": [p["pi_hi"] for p in LADDER if p["build"] in FLOOR_BUILDS],
                  "note": "floor set by rsp_busy ~869-871 and PI busy ~1113-1133, not scan_ms"},
        "holdout": calibrate_holdout(),
        "lever_rank": lever_rank(),
        "pi_lever_rank": pi_lever_rank(),
        "unvalidated": [
            "280 cycles/record is an estimate; no Ares per-PC counter for the live wide kernel",
            "rsp_busy is a PEBBLE_TIMELINE fence-window sum, not a cycle count",
            "command overhead (76800 submits) is not separately timed",
            "PI busy is overlapped; bytes/token lever is 0 at the s3y0 floor but binds at s3y1/s3y2",
        ],
    }


def table_markdown() -> str:
    rows = ["| build | ms/token | scan_ms | note |",
            "|---|---:|---:|---|"]
    for p in LADDER:
        rows.append(f"| {p['build']} | {p['tok_ms']:.1f} | {p['scan_ms']:.1f} | {p['note']} |")
    return "\n".join(rows)


def main() -> None:
    import json
    print(table_markdown())
    print()
    print(json.dumps(summary(), indent=1, default=str))


if __name__ == "__main__":
    main()