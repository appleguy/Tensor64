#!/usr/bin/env python3
"""Tick (codesign/event_sim/rsp_pipe.py) SIM-PIPE-UNVALIDATED prediction per weight-format variant.

Scope: LOOP_BEGIN..LOOP_END of each rsp_wfmt_*.S (one 8x128 slab per iteration); excludes DMA,
prologue/epilogue and contention. Unit: RSP clocks per slab.
Usage: predict_pipe.py [--check] [--physical LOG] [--out JSON]
  --physical LOG  a captured T64BENCH log; prints per-kernel error (measured vs predicted).
  --check         exit nonzero unless every variant parses and simulates.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[2] / "codesign/event_sim/rsp_pipe.py"
VARIANTS = ["w16", "w8_lpv", "w8_luv", "w4_serial", "w4_grouped", "w4_swpipe", "w4_dualfill",
            "w2_xd", "w4_xd", "w3_vcc", "t_vcc", "w4_bat", "t5_bat", "w4_cmp", "w4_bfp"]
SLABS_PER_TILE = {"d256": 2, "d512": 4}
TILES_PER_CTX = 8  # 64-token context / 8 rows per tile

spec = importlib.util.spec_from_file_location("rsp_pipe", PIPE)
pipe = importlib.util.module_from_spec(spec)
sys.modules["rsp_pipe"] = pipe
spec.loader.exec_module(pipe)


def loop_listing(text):
    lines = text.splitlines()
    a = next(i for i, l in enumerate(lines) if "LOOP_BEGIN" in l)
    b = next(i for i, l in enumerate(lines) if "LOOP_END" in l)
    return "\n".join(lines[a + 1:b])


def predict():
    out = {}
    for v in VARIANTS:
        insts = pipe.parse_listing(loop_listing((HERE / f"rsp_wfmt_{v}.S").read_text()))
        r = pipe.simulate(insts, repeat=1)
        r64 = pipe.simulate(insts, repeat=64)
        c = round(r64.cycles / 64, 2)
        out[v] = dict(r.as_dict(), instructions=len(insts), cycles_per_slab=c,
                      cycles_tile_d256=round(c * 2, 1), cycles_tile_d512=round(c * 4, 1),
                      cycles_ctx64_d256=round(c * 2 * TILES_PER_CTX, 1),
                      cycles_ctx64_d512=round(c * 4 * TILES_PER_CTX, 1))
    return {"label": "SIM-PIPE-UNVALIDATED instruction path only; unit = RSP clocks; DMA/prologue/contention not modeled",
            "predicted": out}


def compare(pred, log):
    rows = {}
    for l in Path(log).read_text().splitlines():
        m = re.search(r"T64BENCH,KERNEL,variant=(\w+).*?rsp_cyc_per_slab_x1000=(\d+)", l)
        if m:
            rows[m.group(1)] = int(m.group(2)) / 1000.0
    err = {}
    for v, meas in rows.items():
        p = pred["predicted"][v]["cycles_per_slab"]
        err[v] = {"measured_cyc_per_slab": meas, "predicted": p, "error_pct": round(100 * (p - meas) / meas, 1)}
    return err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--physical")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = predict()
    if a.physical:
        res["per_kernel_error"] = compare(res, a.physical)
    text = json.dumps(res, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    if a.check and not all(res["predicted"][v]["cycles_per_slab"] > 0 for v in VARIANTS):
        sys.exit(1)
