#!/usr/bin/env python3
"""Checks on ChatGPT thread 15 (bit width versus cartridge capacity). CPU only, deterministic, ANALYTIC.

1. tile_mix(): static instruction mix of one 2,048-MAC INT4 tile in rsp_gemv_pipeline_cached_wait.S
   (loop .Lbatch_inner_block runs 4 times, `li t6, 4`; the unpack_preloaded macro is expanded).
2. balance(): roofline-style per-tile time max(PI transfer, RSP clocks + extra decode) for INT4 versus packed INT3 at slow and fast PI.
   Constants: 62.5 MHz RSP clock; PI 14.81 and 19.46 MB/s (fast-PI notes); tile bytes 1,032 / 776 per 2,048-MAC tile
   (1,024 / 768 B of codes + 8 B of scales; the report's 258 / 194 B is one 512-weight quarter-tile, CORRECTED 10-25 after
   thread 17: the RSP clocks below are per 2,048-MAC tile, and codesign/event_sim/weight_check_price_v1.py gives 1,032 B/tile);
   passes = executions per streamed tile (G5L2 runs 2 passes per pack stream);
   RSP-side clocks 827 (SIM-PIPE hot body), 985.99 (stopwatch + async DMA composite, PHYS), 1060.82 (SOL5 stage, PHYS-derived).
   Extra INT3 decode clocks per tile are a free parameter (the thread's +64/+128/+256 scenario bookends), not a prediction.
This is a bound under perfect PI/RSP overlap, not a latency; ms/token comes from the simulator or the console.
"""
import collections
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL = REPO / "benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S"
RSP_HZ = 62.5e6
PI_MBPS = {"slow_14.81": 14.81, "fast_19.46": 19.46}
TILE_BYTES = {"INT4": 1032, "INT3": 776}
PASSES = (1, 2)
RSP_CLOCKS = {"pipe_hot_body_827": 827.0, "async_composite_985.99": 985.99, "sol5_stage_1060.82": 1060.82}
EXTRA_INT3 = (0, 64, 128, 256)


def _ops(lines):
    c = collections.Counter()
    for line in lines:
        line = line.split("#")[0].strip()
        if not line or line.startswith(".") or line.endswith(":"):
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", line)
        if m:
            c[m.group(1).lower()] += 1
    return c


def tile_mix():
    lines = KERNEL.read_text().split("\n")
    loop = next(i for i, l in enumerate(lines) if l.strip().startswith(".Lbatch_inner_block"))
    back = next(i for i, l in enumerate(lines) if i > loop and "bnez t6, .Lbatch_inner_block" in l)
    init = next(i for i, l in enumerate(lines) if i < loop and l.strip() == "li t6, 4")
    ms = next(i for i, l in enumerate(lines) if re.match(r"\s*\.macro\s+unpack_preloaded", l))
    me = next(i for i, l in enumerate(lines) if i > ms and re.match(r"\s*\.endm", l))
    macro, body = _ops(lines[ms + 1:me]), _ops(lines[loop + 1:back + 1])
    calls = body.pop("unpack_preloaded")
    block = collections.Counter(body)
    for k, v in macro.items():
        block[k] += v * calls
    decode = calls * (macro["vand"] + macro["vmudl"])
    vu = sum(v for k, v in block.items() if k.startswith("v"))
    return {
        "loop_count_init_line": init + 1, "loop_label_line": loop + 1, "back_edge_line": back + 1,
        "macro_lines": [ms + 1, me + 1], "macro_calls_per_block": calls, "iterations_per_tile": 4,
        "decode_per_block": decode, "vu_ops_per_block": vu,
        "decode_per_tile": 4 * decode, "vu_ops_per_tile": 4 * vu,
        "dot_per_tile": 4 * (block["vmudh"] + block["vmadh"]),
        "decode_share_of_vu_ops": round(decode / vu, 4),
        "vu_ops_per_tile_over_pipe_827": round(4 * vu / 827, 4),
    }


def balance():
    out = {}
    for pi_name, mbps in PI_MBPS.items():
        pi_clk = {f: TILE_BYTES[f] / (mbps * 1e6) * RSP_HZ for f in TILE_BYTES}
        for (rsp_name, clk), passes in ((rc, p) for rc in RSP_CLOCKS.items() for p in PASSES):
            rsp_name, rsp = f"{rsp_name}|x{passes}", clk * passes
            t4 = max(pi_clk["INT4"], rsp)
            row = {"pi_clocks_int4": round(pi_clk["INT4"], 1), "pi_clocks_int3": round(pi_clk["INT3"], 1),
                   "int4_tile_clocks": round(t4, 1)}
            for extra in EXTRA_INT3:
                t3 = max(pi_clk["INT3"], rsp + extra * passes)
                row[f"int3_extra_{extra}"] = {"tile_clocks": round(t3, 1), "ratio_vs_int4": round(t3 / t4, 4)}
            out[f"{pi_name}|{rsp_name}"] = row
    return out


def run():
    return {"tile_mix": tile_mix(), "balance": balance()}


if __name__ == "__main__":
    res = run()
    (Path(__file__).resolve().parent / "tile_balance_v1_RESULT.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
