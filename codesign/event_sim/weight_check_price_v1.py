#!/usr/bin/env python3
"""Bottom-up pricing of a per-pack integrity check for fast-PI (5,4,15,0) streamed weights (SIM/PHYS/HEUR, CPU only).

Owner decision (selector 2026-10-24, "Per-pack CRC + re-read"): production ROMs verify a check value per weight pack
and re-read at the slow timing (5,5,15,1) on mismatch.  This module prices the check options for the x5v6 streaming
design BEFORE any ROM is built, so the probe ROM and the production choice rest on numbers with a stated origin.

Every input carries a label:
  SOURCE      read from a primary file in this repository (locator given), including derived arithmetic on it
  PHYS        measured on the physical console (locator = the note that holds the measurement)
  SIM-PIPE    `rsp_pipe` instruction-issue estimate on the real kernel text (DMA engine idle, no contention)
  SIM-TICK    frozen Tick prediction (codesign/event_sim/frozen)
  HEUR        a stated assumption or bound with no measurement behind it; ranges are reported, never a point

Nothing here is a console result.  Run: python3 -m codesign.event_sim.weight_check_price_v1 [--json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from . import rsp_residual_account_v1 as resid

ROOT = Path(__file__).resolve().parents[2]
KERNEL = resid.KERNEL
X5V6 = "benchmarks/n64/heldout_x5_v6/x5v6_main.c"

# ---------------------------------------------------------------------------------------------------------------
# Inputs.  (value, label, locator)
INPUTS = {
    "cpu_hz": (93_750_000.0, "SOURCE", "VR4300 PClock nominal; PHYS Count calibration 46,875,216.6578 ticks/s x2 (2026-10-10_vr4300_cache_optimization.md:121)"),
    "rsp_hz": (62_500_000.0, "SOURCE", "RSP clock nominal (rsp_residual_account_v1 conventions: clk = 16 ns)"),
    "line_fill_ns_seq": (427.0, "PHYS", "cached 16 B line fill, sequential: 2026-10-20_rdram_physical_answers_v1.md:51"),
    "line_fill_ns_newrow": (502.0, "PHYS", "cached 16 B line fill when every line opens a new row (+17.6%): same locator"),
    "pi_fast_mbps": (19.46, "PHYS", "(5,4,15,0) streaming rate: 2026-10-24_fast_pi_soak_v1.md Part 1-2"),
    "pi_slow_mbps": (14.815, "PHYS", "(5,5,15,1) streaming rate: same note (control)"),
    "error_free_bytes_fast": (2816 * 2**20, "PHYS", "2,816 MiB at (5,4,15,0), 0 bad words, 0 timeouts: fast_pi_soak_v1.md lines 13, 38, 42, 47 "
                                                   "(128 MiB 10-22 + 1 GiB + 768 MiB + 448 MiB + 448 MiB)"),
    "wall_g5l2_fast_hold_ms": (835.497, "PHYS", "dense G5x2xR2 F1344 fast hold, n=3 (2026-10-24_tick_stack_report_v1.md:47)"),
    "wall_g5l2_fast_sim_ms": (836.201, "SIM-TICK", "frozen heldout_pifast_v2_g5l2_prediction.json forecast/p5_sd8_hold_steady/fast"),
    "pi_busy_g5l2_fast_ms": (712.805, "SIM-TICK", "same JSON, PI_busy_ms_per_token"),
    "pi_idle_g5l2_fast_ms": (123.396, "SIM-TICK", "same JSON, PI_idle_ms_per_token (hold case)"),
    "fast_gain_g5l2_ms": (114.901, "SIM-TICK", "same JSON fast_minus_ctrl (-114.901); paired errors vs PHYS +0.25/+0.29 ms (tick_stack_report_v1.md:47)"),
    "tiles_stage_clk": (1060.8, "PHYS", "SOL5 whole-stage GEMV wall per tile (2026-10-24_rsp_residual_account_and_probe_design_v1.md)"),
    "switch_ms_heur": (0.05, "HEUR", "DOM1 switch: mask IRQ, wait PI idle, 4 register writes, read back (x5v6_main.c:719-726); order 10-50 us"),
    "sp_dma_cmd_clk_heur": (250.0, "HEUR", "one extra SP DMA out per command for the signature (fold + 16 B store)"),
}
V = {k: v[0] for k, v in INPUTS.items()}

# x5v6 record geometry: MAT_ROWS/MAT_COLS at x5v6_main.c:450-451, layer_cpu_off() at 454-460 (codes+scales of 7 matrices,
# each part aligned to 64 B), CPU-read tail = attn_norm + ffn_norm + two step embeds (4 x 512 f32 = 8,192 B).
E_F = 1344
MAT_NAMES = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
MAT_ROWS = (512, 128, 128, 512, E_F, E_F, 512)
MAT_COLS = (512, 512, 512, 512, 512, 512, E_F)
TAIL_BYTES = 4 * 512 * 4


def align64(x: int) -> int:
    return (x + 63) // 64 * 64


def geometry() -> dict:
    codes = [r * c // 2 for r, c in zip(MAT_ROWS, MAT_COLS)]
    scales = [(r // 8) * ((c + 63) // 64) * 2 for r, c in zip(MAT_ROWS, MAT_COLS)]
    off = 0
    for cb, sb in zip(codes, scales):
        off = align64(off + cb)
        off = align64(off + sb)
    record = off + TAIL_BYTES
    tiles = [cb // 1024 for cb in codes]
    return {
        "codes_bytes": sum(codes), "scales_bytes": sum(scales), "cpu_off": off, "record_bytes": record,
        "tail_bytes": TAIL_BYTES, "non_code_bytes": record - sum(codes), "tiles": sum(tiles),
        "matrix_codes": dict(zip(MAT_NAMES, codes)), "matrix_scales": dict(zip(MAT_NAMES, scales)),
        "words": record // 4, "lines": record // 16,
        "readme_record_bytes": 8_272_128 // 6,
    }


CONFIGS = {  # name -> packs (logical loads) per token, passes per pack (X5V6_R)
    "G3R2": {"packs": 6, "passes": 2, "source": "README.md:11 (8,272,128 B/token, 6 loads)"},
    "G5L2": {"packs": 10, "passes": 2, "source": "LOADS_PER_STEP = G x 2 (x5v6_main.c:49); dense G5xR2 (tick_stack_report_v1.md:47)"},
}

# ---------------------------------------------------------------------------------------------------------------
# CPU options.  instr_per_line = instructions executed per 16 B line (counted from the loop sketched in `loop`);
# extra_miss = extra D-cache line fills per stream line from table/stream conflicts in the 8 KiB direct-mapped cache
# (HEUR upper bound: the stream sweeps all 512 sets every 8 KiB, so each table line is evicted once per sweep).
CPU_OPTIONS = [
    dict(key="A_crc32_bitwise", name="CRC32 bitwise (x5e_crc32, x5v6_engram.h:78)", instr_per_line=16 * 43, extra_miss=0.0,
         loop="per bit: andi, subu, and, srl, xor = 5 x 8 + lbu/xor/ptr/branch 3 = 43 per byte", coverage=1.0, strength="CRC32"),
    dict(key="B_crc32_table256", name="CRC32 byte table (1 KiB)", instr_per_line=16 * 10, extra_miss=64 / 512,
         loop="lbu, xor, andi, sll, addu, lw, srl, xor = 8 + 2 load-use bubbles (HEUR) = 10 per byte; 64 table lines / 512 sets",
         coverage=1.0, strength="CRC32"),
    dict(key="C_crc32_slice4", name="CRC32 slice-by-4 (4 KiB)", instr_per_line=4 * 24, extra_miss=256 / 512,
         loop="per word: lw, xor, 4 x (extract, sll, addu, lw) + 3 xor + loop 2 = 21 + 3 bubbles (HEUR) = 24; 256 table lines / 512 sets",
         coverage=1.0, strength="CRC32"),
    dict(key="D_fletcher32", name="word sum + running sum (Fletcher-like, lw/addu)", instr_per_line=13, extra_miss=0.0,
         loop="per word: lw, addu s1, addu s2 = 3 (x4) + 1 loop/4 lines", coverage=1.0, strength="sum-pair"),
    dict(key="E_fletcher64", name="same with ld/daddu (64-bit)", instr_per_line=7, extra_miss=0.0,
         loop="per dword: ld, daddu, daddu = 3 (x2) + 1 loop", coverage=1.0, strength="sum-pair"),
    dict(key="F_sampled_1of16", name="E on 1 of every 16 lines (policy)", instr_per_line=7, extra_miss=0.0,
         loop="as E, 1/16 of the lines", coverage=1 / 16, strength="sum-pair, 6.25% coverage"),
]


def cpu_line_ns(opt: dict, fill_ns: float) -> float:
    cyc_ns = 1e9 / V["cpu_hz"]
    return fill_ns * (1.0 + opt["extra_miss"]) + opt["instr_per_line"] * cyc_ns


def price_cpu(geo: dict, cfg: dict, opt: dict, fill_ns: float) -> dict:
    lines = geo["lines"] * opt["coverage"]
    ms_pack = lines * cpu_line_ns(opt, fill_ns) / 1e6
    return {"ms_per_pack": ms_pack, "ms_per_token": ms_pack * cfg["packs"], "pct_of_wall_g5l2": 100.0 * ms_pack * cfg["packs"] / V["wall_g5l2_fast_hold_ms"]}


def read_floor_ms(geo: dict, cfg: dict, fill_ns: float) -> float:
    return geo["lines"] * fill_ns / 1e6 * cfg["packs"]


# ---------------------------------------------------------------------------------------------------------------
# RSP in-kernel signature (SIM-PIPE).  All 32 vector registers are in use in the production inner block (v00-v15 unpack,
# v16-v23 activations, v24-v27 constants, v28-v31 accumulators).  Constants v25-v27 are merged into v24 lanes e1-e3 and read
# with element broadcast (no issue cost in Pipe), freeing v25-v27 as signature accumulators; vaddc sums each lqv'd vector
# lane-wise mod 2^16.  Placement P2: one vaddc per vand/vmudl quad, which is the cheapest of the placements tried.
SIG_PLACEMENTS = {
    "P1_after_first_quad": [(3, "a"), (3, "b"), (3, "c"), (3, "d")],
    "P2_one_per_quad": [(3, "a"), (7, "b"), (11, "c"), (15, "d")],
    "P3_one_per_quad_late": [(7, "a"), (11, "b"), (15, "c"), (19, "d")],
    "P4_spread": [(3, "a"), (11, "b"), (19, "c"), (23, "d")],
}
SIG_OPS = {"a": "vaddc $v25, $v25, $v03", "b": "vaddc $v26, $v26, $v07", "c": "vaddc $v27, $v27, $v11", "d": "vaddc $v26, $v26, $v15"}


def _macro(text: str) -> str:
    m = re.search(r"\.macro unpack_preloaded\n(.*?)\n\.endm", text, re.S)
    if not m:
        raise ValueError("unpack_preloaded macro not found")
    return m.group(1)


def merged_constants(mac: str) -> str:
    mac = mac.replace("$v25", "$v24.e1").replace("$v26", "$v24.e2").replace("$v27", "$v24.e3")
    return re.sub(r"(vand\s+\$v\d+, \$v\d+, \$v24)(?!\.)", r"\1.e0", mac)


def with_signature(mac: str, placement: list[tuple[int, str]]) -> str:
    lines = [x for x in mac.split("\n") if x.strip() and not x.strip().startswith("#")]
    out = []
    for i, ln in enumerate(lines):
        out.append(ln)
        out.extend("    " + SIG_OPS[k] for pos, k in placement if pos == i)
    return "\n".join(out)


def _tile_cycles(text: str, mac: str) -> "resid.Path_":
    t2 = text.replace(_macro(text), mac) if mac != _macro(text) else text
    return resid.inner_cycles(resid.Program(resid._find_kernel_region(t2)), {"unpack_preloaded": mac})


def rsp_signature(text: str | None = None) -> dict:
    text = text if text is not None else KERNEL.read_text()
    mac = _macro(text)
    base = resid.inner_block_cycles(text)
    merged = merged_constants(mac)
    out = {"base_clk_per_tile": base.cycles, "base_instr": base.instructions,
           "merged_constants_clk": _tile_cycles(text, merged).cycles, "placements": {}}
    for name, pl in SIG_PLACEMENTS.items():
        p = _tile_cycles(text, with_signature(merged, pl))
        out["placements"][name] = {"clk_per_tile": p.cycles, "delta": p.cycles - base.cycles, "instr": p.instructions}
    best = min(out["placements"], key=lambda n: out["placements"][n]["delta"])
    out["best"] = best
    out["delta_clk_per_tile"] = out["placements"][best]["delta"]
    return out


def price_rsp(geo: dict, cfg: dict, sig: dict) -> dict:
    tiles_tok = geo["tiles"] * cfg["packs"] * cfg["passes"]
    clk = tiles_tok * sig["delta_clk_per_tile"]
    cmds = len(MAT_NAMES) * cfg["packs"] * cfg["passes"]
    clk_cmd = cmds * V["sp_dma_cmd_clk_heur"]
    return {"tile_executions": tiles_tok, "ms_per_token_sig": clk / V["rsp_hz"] * 1e3,
            "ms_per_token_cmd_dma_heur": clk_cmd / V["rsp_hz"] * 1e3,
            "pct_of_stage_per_tile": 100.0 * sig["delta_clk_per_tile"] / V["tiles_stage_clk"]}


def price_companion(geo: dict, cfg: dict) -> dict:
    """CPU check (option E) of everything the RSP signature does not cover: scales (scalar lhu path) + norms/embeds."""
    lines = geo["non_code_bytes"] // 16
    opt = next(o for o in CPU_OPTIONS if o["key"] == "E_fletcher64")
    ms_pack = lines * cpu_line_ns(opt, V["line_fill_ns_seq"]) / 1e6
    return {"bytes": geo["non_code_bytes"], "lines": lines, "ms_per_pack": ms_pack, "ms_per_token": ms_pack * cfg["packs"]}


# ---------------------------------------------------------------------------------------------------------------
def error_model(geo: dict, cfg: dict) -> dict:
    words_free = V["error_free_bytes_fast"] / 4
    lam = 3.0 / words_free                                     # rule of three, 95% upper bound per 32-bit word
    pack_s_fast = geo["record_bytes"] / (V["pi_fast_mbps"] * 1e6)
    pack_s_slow = geo["record_bytes"] / (V["pi_slow_mbps"] * 1e6)
    mat_max = max(geo["matrix_codes"].values()) + max(geo["matrix_scales"].values())
    mat_slow = mat_max / (V["pi_slow_mbps"] * 1e6)
    err_per_token = lam * geo["words"] * cfg["packs"]
    # record granularity: wait for the chained next DMA (<= one record at fast), switch, re-read at slow, restore.
    reread_record_ms = (pack_s_fast + pack_s_slow) * 1e3 + 2 * V["switch_ms_heur"]
    reread_matrix_ms = (pack_s_fast + mat_slow) * 1e3 + 2 * V["switch_ms_heur"]
    return {"lambda95_per_word": lam, "errors_per_token_95": err_per_token, "tokens_per_error_95": 1.0 / err_per_token,
            "pack_ms_fast": pack_s_fast * 1e3, "pack_ms_slow": pack_s_slow * 1e3, "matrix_ms_slow": mat_slow * 1e3,
            "reread_record_ms_worst": reread_record_ms, "reread_matrix_ms_worst": reread_matrix_ms,
            "expected_ms_per_token_record_95": err_per_token * reread_record_ms,
            "expected_ms_per_token_matrix_95": err_per_token * reread_matrix_ms,
            "expected_ms_per_token_point": 0.0}


def build() -> dict:
    geo = geometry()
    sig = rsp_signature()
    r = {"inputs": {k: {"value": v[0], "label": v[1], "locator": v[2]} for k, v in INPUTS.items()}, "geometry": geo,
         "configs": CONFIGS, "rsp_signature": sig, "options": {}, "error": {}}
    for cname, cfg in CONFIGS.items():
        opts = {}
        for o in CPU_OPTIONS:
            opts[o["key"]] = {"seq": price_cpu(geo, cfg, o, V["line_fill_ns_seq"]), "newrow": price_cpu(geo, cfg, o, V["line_fill_ns_newrow"]),
                              "coverage": o["coverage"], "instr_per_line": o["instr_per_line"], "extra_miss": o["extra_miss"], "name": o["name"]}
        rsp = price_rsp(geo, cfg, sig)
        comp = price_companion(geo, cfg)
        opts["RSP_signature_plus_cpu_companion"] = {
            "rsp": rsp, "companion": comp,
            "ms_per_token": rsp["ms_per_token_sig"] + rsp["ms_per_token_cmd_dma_heur"] + comp["ms_per_token"],
            "pct_of_wall_g5l2": 100.0 * (rsp["ms_per_token_sig"] + rsp["ms_per_token_cmd_dma_heur"] + comp["ms_per_token"]) / V["wall_g5l2_fast_hold_ms"]}
        opts["read_floor_ms_per_token"] = read_floor_ms(geo, cfg, V["line_fill_ns_seq"])
        r["options"][cname] = opts
        r["error"][cname] = error_model(geo, cfg)
    return r


def print_report(r: dict) -> None:
    g = r["geometry"]
    print("record %d B = codes %d + scales %d + tail %d (non-code %d); tiles %d; words %d; lines %d (README %d)" % (
        g["record_bytes"], g["codes_bytes"], g["scales_bytes"], g["tail_bytes"], g["non_code_bytes"], g["tiles"], g["words"], g["lines"], g["readme_record_bytes"]))
    s = r["rsp_signature"]
    print("RSP signature (SIM-PIPE): base %d clk/tile, merged constants %d, best %s +%d clk/tile; all: %s" % (
        s["base_clk_per_tile"], s["merged_constants_clk"], s["best"], s["delta_clk_per_tile"],
        {k: v["delta"] for k, v in s["placements"].items()}))
    for cname in CONFIGS:
        print("\n%s (%d packs/token, %s):" % (cname, CONFIGS[cname]["packs"], CONFIGS[cname]["source"]))
        o = r["options"][cname]
        print("  CPU read-only floor %.1f ms/token" % o["read_floor_ms_per_token"])
        for k, v in o.items():
            if k.startswith("RSP"):
                pct = "(%.2f%% of wall)" % v["pct_of_wall_g5l2"] if cname == "G5L2" else ""
                print("  %-34s %7.2f ms/token %s: sig %.2f + cmd-DMA %.3f + CPU companion %.2f" % (
                    k, v["ms_per_token"], pct, v["rsp"]["ms_per_token_sig"], v["rsp"]["ms_per_token_cmd_dma_heur"], v["companion"]["ms_per_token"]))
            elif isinstance(v, dict):
                pct = "(%5.1f%% of wall)" % v["seq"]["pct_of_wall_g5l2"] if cname == "G5L2" else ""
                print("  %-34s %8.2f ms/pack %8.1f ms/token %s [new-row fill: %.1f ms/token]" % (
                    k, v["seq"]["ms_per_pack"], v["seq"]["ms_per_token"], pct, v["newrow"]["ms_per_token"]))
        e = r["error"][cname]
        print("  errors: lambda95 %.3g/word -> %.4f errors/token (1 per %.0f tokens at the bound); re-read worst %.1f ms (record), %.1f ms (matrix); expected %.2f / %.2f ms/token at the bound, 0 at the point estimate" % (
            e["lambda95_per_word"], e["errors_per_token_95"], e["tokens_per_error_95"], e["reread_record_ms_worst"], e["reread_matrix_ms_worst"],
            e["expected_ms_per_token_record_95"], e["expected_ms_per_token_matrix_95"]))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    r = build()
    if "--json" in argv:
        print(json.dumps(r, indent=1, sort_keys=True))
    else:
        print_report(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
