"""Pair the signed-Q8 guest's overlaid RSP calls and measured host stages.

Positive savings are control minus treatment. Raw launches include start/stop,
so a Count difference need not equal an instruction-cycle difference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .q8_head_band import ACT_BYTES, OUTPUT_BYTES, WEIGHT_BYTES, TICK_HZ

ARMS = "a0 b1 b2 a3 a4 b5 b6 a7".split()
STAGES = ("quant", "setup", "sp_in", "launch", "reduce", "wait", "sp_out", "winner_ticks")


def score(record, *, prior=None):
    if record["mode"] not in ("issue", "packet") or not record["timing_usable"]:
        raise ValueError("expected signed Q8 timing")
    if (record["unit"] != "Count" or record["logits"] != 2048 or record["repeats"] != 128
            or [item["case"] for item in record["cases"]] != ARMS):
        raise ValueError("incomplete mirrored groups")
    if prior is not None and record["mode"] != "issue":
        raise ValueError("different kernel than the signed issue forecast")
    groups = record["cases"]
    pairs = [tuple(sorted(groups[i:i+2], key=lambda x: x["case"])) for i in range(0, 8, 2)]
    raw = [arm["raw"] for arm in groups]
    if any(x["errors"] or x["calls"] != 128 or x["run"] <= 0 for x in raw):
        raise ValueError("inconsistent raw run")
    per_call = [(a["raw"]["run"] - b["raw"]["run"]) / 128 for a, b in pairs]
    metrics = dict(raw_a=mean(x["run"] for x in raw[0::4]+raw[3::4]) / 128,
                   raw_b=mean(x["run"] for x in raw[1::4]+raw[2::4]) / 128,
                   saved_per_call=mean(per_call), median_per_call=median(per_call),
                   raw_wins=sum(d > 0 for d in per_call))
    metrics["raw_pct"] = metrics["saved_per_call"] / metrics["raw_a"] * 100
    if prior is not None:
        metrics.update(predicted_count=prior["saved_count"],
                       raw_residual=metrics["saved_per_call"] - prior["saved_count"])
    bands = {}
    for index, (width, winner) in enumerate(((768, 80), (512, 75))):
        tiles = width // 16
        rows = []
        for arm in groups:
            row = arm["bands"][index]
            if (len(arm["bands"]) != 2 or row["cols"] != width or row["winner"] != winner
                    or row["tiles"] != tiles or row["early"] != tiles-1 or row["errors"]
                    or row["total"] != sum(row[k] for k in STAGES)):
                raise ValueError("band work or partition mismatch")
            rows.append(row)
        contrasts = []
        for i, (a, b) in enumerate(pairs):
            x, y = a["bands"][index], b["bands"][index]
            delta = {k: x[k]-y[k] for k in (*STAGES, "total")}
            contrasts.append(dict(a=a["case"], b=b["case"], delta=delta,
                                  post_quant=delta["total"] - delta["quant"],
                                  fully_exposed=per_call[i]*tiles))
        terms = {k: mean(p["delta"][k] for p in contrasts) for k in (*STAGES, "total")}
        old = mean(c["bands"][index]["total"] for c, _ in pairs)
        total = terms["total"]
        scale = f"w{width}_"
        costs = dict(control=old, treatment=old-total, count=total,
                     time_us=total * 1e6 / TICK_HZ, pct=100 * total / old,
                     post_quant=total-terms["quant"], fully_exposed=mean(per_call)*tiles,
                     wins=sum(p["delta"]["total"]>0 for p in contrasts),
                     median=median(p["delta"]["total"] for p in contrasts),
                     old_first=mean(p["delta"]["total"] for p in contrasts[::2]),
                     new_first=mean(p["delta"]["total"] for p in contrasts[1::2]))
        metrics.update({scale+k: v for k, v in {**costs, **terms}.items()})
        bands[width] = dict(pairs=contrasts, stages=terms, calls=tiles,
                            bytes_in=tiles*(ACT_BYTES + WEIGHT_BYTES),
                            bytes_out=tiles*OUTPUT_BYTES, metrics=costs)
    return dict(mode=record["mode"], metrics=metrics, raw_delta_per_call=per_call, widths=bands,
                scope="CP0 Count. Independent synthetic bands with SP DMA. Excludes cart, "
                      "full vocabulary sweeps and other inference work.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.capture.read_text()),
                   prior=json.loads(args.prior.read_text()) if args.prior else None)
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"], indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
