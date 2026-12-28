"""Count exact native Q4_K jobs, traffic and exposure under shorter work windows.

The RSP feasibility fixture supplies shape and arithmetic only. No elapsed
emulator data, kernel speedup or physical timing is imported.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

from .v8_native_buffers import calendar, projection_runs
from .v8_native_overlap import STEPS, bands
from .v8_sd_answer import stages
from .v8_sd_profile import HZ, callbacks, observations

IMEM = 264
WORDS = {512: 1503, 768: 2239}
TILE = 4
PLANS = {"within_1": ("within", 1, {}), "chain_2": ("chain", 2, {}),
         "chain_poll2": ("chain", 2, dict(check=32, poll=256, reserve=256))}


def batch(rows, jobs, cols):
    """One band. Each activation has already been quantized by the caller.

    Job-major can load one activation for every tile of that job. Alternating
    forward and reverse job order for successive tiles keeps the last input
    loaded and never reuses the weight region across tiles. Each job retains
    the native row and dot order. No batch reads beyond the band.
    """
    if rows <= 0 or jobs <= 0 or cols not in WORDS:
        raise ValueError("bad shape")
    tiles, tail = divmod(rows, TILE)
    launches = tiles * jobs
    blocks = cols // 256
    stride = 144 * blocks
    c = Counter(bands=1, band_rows=rows, jobs=jobs, output_dots=rows*jobs,
                terms=rows*jobs*cols, native_bytes=rows*stride, launches=launches,
                tail_dots=tail*jobs, tail_terms=tail*jobs*cols, tiles=tiles,
                rsp_words=launches*WORDS[cols], raw_bytes=launches*TILE*blocks*32,
                shape_bytes=8 if tiles else 0, shifted_one_bytes=cols*2 if tiles else 0,
                covered_count=launches*TILE*cols*15//4,
                tail_count=tail*jobs*cols*15//4)
    # Raw DMA, shape DMA and every explicit input transfer are charged.
    orders = {"job": (launches, jobs), "tile": (tiles, 1+tiles*(jobs-1))}
    for tag, (weight, activation) in orders.items():
        if not tiles:
            weight = activation = 0
        c[tag+"_activation_bytes"] = activation*2*cols
        c[tag+"_weight_bytes"] = weight*TILE*stride
        c[tag+"_dmas"] = weight+activation+launches+int(bool(tiles))
        c[tag+"_bytes"] = (c[tag+"_activation_bytes"] + c[tag+"_weight_bytes"]
                            + c["raw_bytes"] + c["shape_bytes"])
    return c


def verify_shapes(diag):
    rows = diag["rows"]
    plan, = rows["PLAN"]
    if (plan["rows"], plan["batch"], plan["imem"]) != (64, TILE, IMEM):
        raise ValueError("wrong RSP shape")
    if (rows["END"] != [{"cases": 24, "bad": 0}] or len(rows["CASE"]) != 24
            or any(r["fp_bad"] or r["guard"] for r in rows["CASE"])
            or any(r["bad"] for r in rows["RAW"])
            or sorted((r["cols"], r["fixture"], r["groups"]) for r in rows["RAW"])
            != [(w, f, 64*w//32) for w in sorted(WORDS) for f in range(3)]):
        raise ValueError("incomplete functional evidence")


def transformations(census, tape, routes, scalar, parts):
    req = list(stages(tape, routes, "b18", census["vocabulary"]))
    records = bands(req, scalar)
    by_index = {c.index: records[c.file_call] for c in callbacks(req) if c.file_call in records}
    total, by_step, by_width = Counter(), defaultdict(Counter), defaultdict(Counter)
    prices = {}
    for step in STEPS:
        for c in parts[step]:
            b = by_index[c.index]
            if b.item == "down":
                if scalar["phases"][step]["layers"][b.layer]["down_format"] != "q4_affine":
                    continue
                width = 512
            elif b.item in ("gate", "up"):
                width = 768
            else:
                continue
            m = batch(c.rows, b.jobs, width)
            if c.slots != 2*(m["covered_count"]+m["tail_count"]) or c.index in prices:
                raise ValueError("callback order, shape or issue floor changed")
            prices[c.index] = m
            for dst in (total, by_step[step], by_width[width]):
                dst.update(m)
        origin = scalar["phases"][step]["families"]["q4_affine"]
        s = by_step[step]
        if ((s["terms"], s["native_bytes"], s["output_dots"])
                != (origin["dot_terms"], origin["weight_payload"], origin["output_dots"])):
            raise ValueError("not every native Q4 affine term was counted")
    return prices, total, by_step, by_width


def change(parts, prices, percent):
    """All-in batch sensitivity relative to the original issue floor."""
    if not 0 <= percent <= 100:
        raise ValueError("outside sensitivity")
    def transform(c):
        p = prices.get(c.index)
        if p is None:
            return c
        count = p["tail_count"] + p["covered_count"]*percent//100
        return replace(c, slots=count*2)
    return {step: [transform(c) for c in items] for step, items in parts.items()}


def price(census, physical, tape, routes, scalar, diag, reference):
    verify_shapes(diag)
    parts, control = projection_runs(census, observations(physical), tape, routes, scalar)
    prices, total, phases, widths = transformations(census, tape, routes, scalar, parts)
    metrics = dict(launches=total["launches"], tail_dots=total["tail_dots"],
                   total_output_dots=total["output_dots"], raw_bytes=total["raw_bytes"],
                   covered_scalar_floor_s=total["covered_count"]/HZ,
                   scalar_tail_floor_s=total["tail_count"]/HZ,
                   sp_bytes_saved=total["job_bytes"]-total["tile_bytes"],
                   rsp_instructions=total["rsp_words"], imem_once_bytes=IMEM)
    for tag in ("job", "tile"):
        metrics[tag+"_sp_bytes"] = total[tag+"_bytes"]+IMEM
        metrics[tag+"_sp_dmas"] = total[tag+"_dmas"]+1
    for width, info in widths.items():
        metrics[f"break_even_{width}_count"] = info["covered_count"]/info["launches"]
    table = {}
    for pct in (100, 75, 50, 25, 0):
        changed = change(parts, prices, pct)
        gross = sum((a.slots-b.slots)//2 for step in STEPS
                    for a, b in zip(parts[step], changed[step]))/HZ
        row = dict(gross_s=gross)
        for policy, (scope, depth, options) in PLANS.items():
            matched = reference["scenarios"][policy]
            measured = calendar(changed, control, scope, depth, **options)
            if pct == 100 and measured["phases"] != matched["phases"]:
                raise ValueError("transport control did not reproduce")
            penalty = measured["exposed_s"] - matched["exposed_s"]
            row[policy] = dict(exposed_s=measured["exposed_s"], extra_exposed_s=penalty,
                               net_s=gross-penalty, hidden_s=measured["mean"]["hidden"]/HZ,
                               per_phase_exposed_change_s={step: matched["phases"][step]["saved_s"]
                                - measured["phases"][step]["saved_s"] for step in STEPS})
            metrics[f"{policy}_{pct}_net_s"] = gross-penalty
        table[pct] = row
    return dict(task="trial-dlq.12.45.24.346", evidence="SIM-UNVALIDATED",
                metrics=metrics, phases=phases, widths=widths, total=total, sensitivity=table,
                scope="Assumed all-in Count fraction per covered four-row launch, including "
                      "setup, CPU fold and handoffs. Tail unchanged. Zero is a bound only. "
                      "Polling assumes evenly spaced row progress. No emulator price.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ("census", "physical", "tape", "routes", "scalar", "diag", "reference")
    for k in keys:
        parser.add_argument(k, type=Path)
    args = vars(parser.parse_args())
    result = price(*(p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
                     for k, p in args.items()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.346
