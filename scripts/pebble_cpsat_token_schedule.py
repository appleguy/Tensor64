#!/usr/bin/env python3
"""Pebble-25M per-token N64 schedule as a CP-SAT steady-state problem.

Resources: VR4300 CPU, RSP, PI (cart stream), SP-DMA.  Decisions (joint):
  * which of the 21 quantized matrices are RDRAM-pinned (tile bytes, knapsack
    against the RDRAM budget, jointly with SSM state, KV, conv ring, scratch
    and the PI staging buffer),
  * the PI staging-buffer size (buffer depth in chunks),
  * PI issue order / prefetch across layers and across tokens (steady state:
    three unrolled token copies at period T, exact for the windows used),
  * per Mamba layer: selective scan on the CPU with FP16 state, CPU with FP32
    state, or RSP with INT16 state,
  * per attention layer: attention core (QK, softmax, AV) on the CPU or RSP,
  * producer-side CPU/RSP pipelining (offline row reorder of the producing
    matrix) as a scenario switch.

Objective: minimise the steady-state period T (s/token).

Every constant carries an evidence class and a source.  MEASURED-PHYS inputs
are taken as given; ANALYTIC terms carry a (low, central, high) range and the
script solves the central, low and high cost sets.  RSP GEMV cycles are
SIM-PIPE-UNVALIDATED and priced per kernel: v1 (pebble_tile_gemv.S, T64TIL02,
invalid RSP code, historical only) or v2 (pebble_tile_gemv_v2.S, T64TIL03,
default).  The schedule itself is SIM-CPSAT.

Usage (needs ortools):
  python3 scripts/pebble_cpsat_token_schedule.py --out result.json \
      [--kernel {v1,v2}] [--manifest pack.gptq.manifest.json] \
      [--rsp-json rsp_gemv_prediction.real.json] \
      [--time-limit 120] [--workers 16] [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "codesign"))
import pwd0  # noqa: E402

# --------------------------------------------------------------------------
# Clocks
TICK_HZ = 46_875_000          # CP0 Count
CPU_HZ = 93_750_000
RSP_HZ = 62_500_000
US = 1_000_000

# --------------------------------------------------------------------------
# Model geometry (pack manifest geometry block)
D_MODEL, D_INNER, D_STATE, D_CONV, M_HEADDIM = 608, 1216, 128, 4, 64
M_HEADS = D_INNER // M_HEADDIM            # 19
CONV_CH = D_INNER + 2 * D_STATE           # 1472
IN_ROWS = 2 * D_INNER + 2 * D_STATE + M_HEADS  # 2707
A_HEADS, A_HD = 8, 76
MLP, VOCAB, CTX = 2432, 2048, 128
LAYERS = ["m", "m", "m", "a", "m", "m", "m", "a"]
STATE_ELEMS = M_HEADS * M_HEADDIM * D_STATE   # 155,648 per Mamba layer

# 21 quantized matrices: (name, rows, K, bits, code_B, scale_B)
# source: mac.local ~/T64-build/pebble-quality-20261201/out/pack.gptq.manifest.json
MATRICES = [
    ("blocks.0.mixer.in_proj.weight", 2707, 608, 5, 1082800, 54140),
    ("blocks.0.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.1.mixer.in_proj.weight", 2707, 608, 5, 1082800, 54140),
    ("blocks.1.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.2.mixer.in_proj.weight", 2707, 608, 5, 1082800, 54140),
    ("blocks.2.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.3.fc1.weight", 2432, 608, 6, 1167360, 48640),
    ("blocks.3.fc2.weight", 608, 2432, 6, 1108992, 46208),
    ("blocks.3.wo.weight", 608, 608, 4, 194560, 12160),
    ("blocks.3.wqkv.weight", 1824, 608, 6, 875520, 36480),
    ("blocks.4.mixer.in_proj.weight", 2707, 608, 5, 1082800, 54140),
    ("blocks.4.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.5.mixer.in_proj.weight", 2707, 608, 5, 1082800, 54140),
    ("blocks.5.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.6.mixer.in_proj.weight", 2707, 608, 6, 1299360, 54140),
    ("blocks.6.mixer.out_proj.weight", 608, 1216, 6, 554496, 23104),
    ("blocks.7.fc1.weight", 2432, 608, 5, 972800, 48640),
    ("blocks.7.fc2.weight", 608, 2432, 6, 1108992, 46208),
    ("blocks.7.wo.weight", 608, 608, 5, 243200, 12160),
    ("blocks.7.wqkv.weight", 1824, 608, 6, 875520, 36480),
    ("wte.weight", 2048, 608, 6, 983040, 40960),
]
CODE_TOTAL, SCALE_TOTAL = 17_570_320, 791_400
LEDGER_PIN = ["blocks.3.fc1.weight", "blocks.3.wo.weight", "blocks.4.mixer.out_proj.weight",
              "blocks.7.fc1.weight", "blocks.7.wo.weight"]

# RSP GEMV cycles, SIM-PIPE-UNVALIDATED.  Two kernels:
#  v1  benchmarks/n64/rsp/pebble_tile_gemv.S, T64TIL02, one row loop per width.
#      source: mac.local ~/T64-build/pebble-real-20261201/out/rsp_gemv_prediction.real.json
#      NOTE: v1 is not valid RSP code (bad vector lane use, no horizontal sum);
#      kept only to reproduce the superseded 2026-12-01 numbers.
#  v2  benchmarks/n64/rsp/pebble_tile_gemv_v2.S, T64TIL03, one 8-row block per
#      iteration.  source: scripts/predict_pebble_rsp_gemv.py --kernel v2
#      (2026-12-01_pebble25_rsp_gemv_superopt.md, commit c5e8e15b4).
RSP_KERNELS = {
    "v1": {"layout": "T64TIL02", "row_block": 1,
           "cyc_per_row": {4: 76.875, 5: 101.875, 6: 100.875},
           "total_cyc": 39_936_068},
    "v2": {"layout": "T64TIL03", "row_block": 8,
           "cyc_per_row": {4: 14.6094, 5: 21.1094, 6: 20.1094},
           "cyc_per_block": {4: 116.875, 5: 168.875, 6: 160.875},
           "total_cyc": 8_095_872},
}
TIL03_PAD_TOTAL = 13_000        # short last blocks of in_proj padded to 8 rows

# --------------------------------------------------------------------------
# Cost terms: name -> dict(low, central, high, unit, evidence, source)
def T(central, low=None, high=None, unit="", ev="ANALYTIC", src=""):
    return {"central": central, "low": central if low is None else low,
            "high": central if high is None else high, "unit": unit,
            "evidence": ev, "source": src}

TERMS = {
    # PI
    "pi_Bps": T(pwd0.rate("pwd4"), unit="B/s", ev="MEASURED-PHYS", src=pwd0.source("pwd4")),
    "pi_chunk_B": T(131_072, unit="B", ev="CHOICE", src="PI DMA chunk granularity (schedule parameter)"),
    "pi_isr_ticks": T(600, 300, 2000, "CP0 ticks per PI chunk (issue + completion ISR)", "ANALYTIC",
                      "no Pebble-shaped PI ISR measurement; codesign/tick_e2e/calibration.py isr_ticks is Falcon-trace-only"),
    # CPU, measured production kernels (CP0 ticks; affine per element)
    "norm_quant_tpe": T(112.57421875, unit="ticks/elt", ev="MEASURED-PHYS",
                        src="codesign/tick_e2e/cpu_whole_numerics_calibration.json:100 (intercept :98)"),
    "act_quant_tpe": T(62.68359375, unit="ticks/elt", ev="MEASURED-PHYS",
                       src="codesign/tick_e2e/cpu_whole_numerics_calibration.json:51 (intercept :49)"),
    "residual_tpe": T(16.044270833, unit="ticks/elt", ev="MEASURED-PHYS",
                      src="codesign/tick_e2e/cpu_whole_numerics_calibration.json:149"),
    "swiglu_tpe": T(129.79817708, unit="ticks/elt", ev="MEASURED-PHYS",
                    src="codesign/tick_e2e/cpu_whole_numerics_calibration.json:198 (y*silu(z); also used as SiLU proxy)"),
    "sampler_2048_ticks": T(30_694.0, unit="ticks", ev="MEASURED-PHYS",
                            src="codesign/tick_e2e/sampler_calibration.json:323"),
    "softmax_tpk": T(164.36197917, 55.140625, 164.36197917, "ticks/key/head", "MEASURED-PHYS",
                     "codesign/tick_e2e/softmax_weight_calibration.json:59 smooth_worst (low = peaky_random :29)"),
    "softmax_icpt": T(1484.33, 1555.0, 1484.33, "ticks/head", "MEASURED-PHYS",
                      "codesign/tick_e2e/softmax_weight_calibration.json:56/:26"),
    # CPU, analytic over measured primitives
    "q10_tpe": T(5.0, 3.0, 8.0, "ticks/output (Q10 int -> FP32)", "ANALYTIC",
                 "2026-12-01_pebble25_rspq_prologue_slack.md (~10 cycles est.)"),
    "conv_cyc": T(38.0, 25.0, 60.0, "CPU cycles/channel excl. SiLU (4 MAC, FP16 ring shift)", "ANALYTIC",
                  "4 MAC x 2 FP ops x 2 cyc (cpu_numerics_stream_calibration.json:173,:251) + FP16 pack/unpack"),
    "gelu_vs_swiglu": T(1.3, 1.0, 2.0, "x swiglu_tpe (exact GELU uses erff)", "ANALYTIC", "pebble_ops.c:27"),
    "transc_cyc": T(150.0, 100.0, 300.0, "CPU cycles per expf/log1pf", "ANALYTIC",
                    "docs/research_notes/2026-10-10_vocab_compression_and_lm_head.md:164"),
    "scan_fp32_cyc": T(14.0, 11.0, 20.0, "CPU cycles/state elt compute (3 mul + 2 add @2 cyc + 3 mem + loop)", "ANALYTIC",
                       "FPU 2.0 cyc/op independent: cpu_numerics_stream_calibration.json:173,:251"),
    "scan_fp16_extra_cyc": T(16.0, 10.0, 30.0, "CPU cycles/state elt FP16<->FP32 software convert", "ANALYTIC",
                             "VR4300 has no FP16; integer bit ops"),
    "line_fill_Bps": T(36.22e6, unit="B/s", ev="MEASURED-PHYS",
                       src="docs/research_notes/2026-11-17_cpu_data_path_probe.md:28 (ld_line)"),
    "writeback_Bps": T(40.19e6, unit="B/s", ev="MEASURED-PHYS",
                       src="docs/research_notes/2026-11-17_cpu_data_path_probe.md:28 (cde_sd_wb)"),
    "mem_overlap": T(1.0, 0.6, 1.0, "fraction of state line traffic not hidden behind compute", "ANALYTIC",
                     "in-order VR4300 blocks on miss; low assumes partial hit-under-writeback"),
    "scan_cap_cyc": T(0.0, 0.0, 75.0, "if >0, CPU cycles/state update floor (Falcon profile)", "EMULATOR/PROFILE",
                      "codesign/event_sim/arm_pricing_v1.py:26 (FALCON_CPU_CYCLES_PER_STATE_UPDATE=75)"),
    "attn_mac_cyc": T(8.0, 5.0, 14.0, "CPU cycles per INT8-KV MAC (lb, cvt, mul, add)", "ANALYTIC", "pebble_ops.c:216-245"),
    "embed_cyc": T(20.0, 10.0, 40.0, "CPU cycles per decoded embedding code", "ANALYTIC", ""),
    "pi_contention_cpu_stream": T(1.037, unit="x", ev="MEASURED-PHYS",
                                  src="docs/research_notes/ULTRA_DECISION_LEDGER.md:178 (cold line-fill under PI)"),
    "pi_contention_cpu_compute": T(1.003, unit="x", ev="MEASURED-PHYS",
                                   src="docs/research_notes/ULTRA_DECISION_LEDGER.md:178"),
    # RSP
    "gemv_scale": T(1.0, 1.0, 1.15, "x SIM-PIPE cycles (bank conflicts, unmodelled stalls)", "ANALYTIC",
                    "2026-12-01_pebble25_rsp_tile_gemv.md §6"),
    "rspq_us": T(21.3, 5.0, 21.3, "us per RSPQ command (round-trip upper bound)", "MEASURED-PHYS",
                 "docs/research_notes/ULTRA_DECISION_LEDGER.md:178 (~0.9-1.0k-tick round trip)"),
    "prologue_cyc": T(4.0, 2.0, 8.0, "RSP cycles per activation value", "ANALYTIC",
                      "2026-12-01_pebble25_rspq_prologue_slack.md"),
    "sp_dma_Bps": T(150e6, 225e6, 120e6, "B/s SP DMA under CPU streams", "MEASURED-PHYS",
                    "docs/research_notes/2026-11-17_cpu_data_path_probe.md:224 (150-225 loaded; high is ANALYTIC margin)"),
    "sp_dma_contention": T(1.04, unit="x", ev="MEASURED-PHYS", src="docs/research_notes/ULTRA_DECISION_LEDGER.md:178"),
    "rsp_scan_cyc_per_row": T(141.0, 113.0, 226.0, "RSP cycles per (head,p) row of 128 INT16 states", "ANALYTIC",
                              "rsp_mamba_scan.S 102 instr per 64-state row (2026-10-25_mamba2_rsp_scan_cost_chatgpt_report_v1.md); vector part doubled for N=128"),
    "rsp_attn_cyc_per_mac": T(0.5, 0.25, 1.0, "RSP cycles per INT8 attention MAC", "ANALYTIC", "no Pebble RSP attention kernel"),
    "rsp_softmax_cyc_per_key": T(12.0, 6.0, 30.0, "RSP cycles per key per head (exp LUT)", "ANALYTIC", ""),
    "imem_switch_ticks": T(625.0, unit="ticks per overlay load (3840 B)", ev="MEASURED-PHYS",
                           src="codesign/tick_e2e/imem_page_cost_calibration.json:15"),
}

# RDRAM accounting (B). Ledger decomposition:
# archive/paperclip-workspace/lead/pebble25-opt/pebble25_policy_ledger_price.py:63-65 and
# /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121/pebble25_128_roofline.py:20-26
RAM = {
    "runtime_scratch": 1_400_000, "linked_overhead": 120_704, "extra_stack": 66_560,
    "extra_safety": 131_072, "controls_f32": 233_944, "conv_ring_fp16": 70_656,
    "kv_int8_with_scales": 319_488,
}
BASE_FIXED = sum(RAM.values())        # 2,342,424
LEDGER_STAGE = 262_144
STATE_B = {"cpu16": STATE_ELEMS * 2, "cpu32": STATE_ELEMS * 4, "rsp16": STATE_ELEMS * 2}
BUDGET_STRICT = 7_597_480             # .agents/skills/n64-rdram-floorplan-codesign/SKILL.md:7
BUDGET_LEDGER = 8_388_608             # pebble25_128_roofline.py:20 RAM=8 MiB
KV_B, CONV_B, EMBED_ROW_LEDGER = 311_296, 70_656, 480


def tile_bytes(m, kernel="v1"):
    """Quantized tile bytes for the selected layout (T64TIL03 pads short blocks)."""
    base = m[4] + m[5]
    if kernel == "v1":
        return base
    rows, K, bits = m[1], m[2], m[3]
    short = rows % 8
    if not short:
        return base
    return base + math.ceil(K / 64) * (8 - short) * (8 * bits + 2)


def gemv_cycles(m, kernel, scale=1.0):
    """RSP GEMV cycles for one matrix under the selected kernel (before prologue)."""
    k = RSP_KERNELS[kernel]
    rows, K, bits = m[1], m[2], m[3]
    groups = math.ceil(K / 64)
    if kernel == "v1":
        return rows * groups * k["cyc_per_row"][bits] * scale
    blocks = groups * math.ceil(rows / 8)
    return blocks * k["cyc_per_block"][bits] * scale


def mat_index():
    return {m[0]: i for i, m in enumerate(MATRICES)}


# --------------------------------------------------------------------------
def costs(cs, kernel="v1"):
    """Resolve the term set ('low' | 'central' | 'high') into durations in us."""
    v = {k: t[cs] for k, t in TERMS.items()}
    tick = lambda t: t / TICK_HZ * US
    cyc = lambda c: c / CPU_HZ * US
    rcyc = lambda c: c / RSP_HZ * US
    k_cpu = v["pi_contention_cpu_compute"]
    k_str = v["pi_contention_cpu_stream"]

    def aff(tpe_key, n, icpt):
        return max(0.0, tick(v[tpe_key] * n + icpt)) * k_cpu

    c = {}
    c["normq_608"] = aff("norm_quant_tpe", D_MODEL, -1150.5)
    c["normq_1216"] = aff("norm_quant_tpe", D_INNER, -1150.5)
    c["actq"] = lambda n: aff("act_quant_tpe", n, -746.5)
    c["resid_608"] = max(tick(v["residual_tpe"] * D_MODEL), 0) * k_cpu  # intercept dropped (negative)
    c["swiglu"] = lambda n: aff("swiglu_tpe", n, 753.17)
    c["q10"] = lambda n: tick(v["q10_tpe"] * n) * k_cpu
    c["conv_silu"] = cyc(v["conv_cyc"] * CONV_CH) * k_cpu + c["swiglu"](CONV_CH)
    c["dt_heads"] = cyc(3 * v["transc_cyc"] * M_HEADS) * k_cpu
    # CPU scan per layer
    mem16 = (2 / v["line_fill_Bps"] + 2 / v["writeback_Bps"]) * US * v["mem_overlap"] * k_str
    mem32 = (4 / v["line_fill_Bps"] + 4 / v["writeback_Bps"]) * US * v["mem_overlap"] * k_str
    s32 = cyc(v["scan_fp32_cyc"]) * k_cpu + mem32
    s16 = cyc(v["scan_fp32_cyc"] + v["scan_fp16_extra_cyc"]) * k_cpu + mem16
    if v["scan_cap_cyc"] > 0:
        s16 = max(s16, cyc(v["scan_cap_cyc"]))
        s32 = max(s32, cyc(v["scan_cap_cyc"]) * 0.8)
    c["scan_cpu16"] = s16 * STATE_ELEMS
    c["scan_cpu32"] = s32 * STATE_ELEMS
    c["scan_cpu16_per_elt_cyc"] = s16 / US * CPU_HZ
    c["scan_cpu32_per_elt_cyc"] = s32 / US * CPU_HZ
    # RSP scan per layer
    c["scan_rsp"] = rcyc(v["rsp_scan_cyc_per_row"] * M_HEADS * M_HEADDIM) + 2 * tick(v["imem_switch_ticks"]) + v["rspq_us"]
    c["scan_rsp_spdma"] = STATE_ELEMS * 4 / v["sp_dma_Bps"] * US * v["sp_dma_contention"]
    # attention core, per layer, at ctx 128 (worst case in the window)
    macs = 2 * A_HEADS * CTX * A_HD
    rope = cyc(2 * (A_HD // 2) * v["transc_cyc"] + A_HEADS * (A_HD // 2) * 12) * k_cpu
    soft = tick(A_HEADS * (v["softmax_icpt"] + v["softmax_tpk"] * CTX)) * k_cpu
    c["attn_pre_cpu"] = c["q10"](3 * D_MODEL) + rope + c["actq"](2 * D_MODEL)  # Q10, RoPE, KV int8 write
    c["attn_core_cpu"] = cyc(macs * v["attn_mac_cyc"]) * k_cpu + soft
    c["attn_core_rsp"] = (rcyc(macs * v["rsp_attn_cyc_per_mac"] + A_HEADS * CTX * v["rsp_softmax_cyc_per_key"])
                          + 2 * tick(v["imem_switch_ticks"]) + v["rspq_us"])
    c["attn_rsp_extra_cpu"] = c["actq"](D_MODEL) + c["q10"](D_MODEL)  # q quant in, out convert
    c["gelu_2432"] = c["swiglu"](MLP) * v["gelu_vs_swiglu"]
    c["sampler"] = tick(v["sampler_2048_ticks"]) * k_cpu
    c["embed_cpu"] = cyc(D_MODEL * v["embed_cyc"]) * k_cpu
    c["embed_pi"] = 10 * (50 / v["pi_Bps"] * US + 10.0)  # 10 tile-row reads of 50 B + setup (ANALYTIC)
    c["pi_isr"] = tick(v["pi_isr_ticks"])
    c["pi_Bps"] = v["pi_Bps"]
    c["chunk_B"] = int(v["pi_chunk_B"])
    # RSP GEMV per matrix: compute (us), SP DMA (us)
    g = []
    for m in MATRICES:
        name, rows, K, bits, cb, sb = m
        cyc_g = gemv_cycles(m, kernel, v["gemv_scale"])
        cyc_g += K * v["prologue_cyc"]
        comp = rcyc(cyc_g) + v["rspq_us"]
        dma = (cb + sb + rows * 4 + K * 2) / v["sp_dma_Bps"] * US * v["sp_dma_contention"]
        g.append({"name": name, "gemv_us": comp, "spdma_us": dma, "tile_B": tile_bytes(m, kernel), "rows": rows})
    c["gemv"] = g
    return c


# --------------------------------------------------------------------------
def build_chain(c, cfg):
    """Per-token chain description.  Each stage: dict(name, res, dur_us, kind...).
    Alternatives (scan / attention placement) are expressed as option groups."""
    idx = mat_index()
    pipe = cfg["pipelining"]
    L = []

    def gemv(mname):
        return {"kind": "gemv", "m": idx[mname], "name": "GEMV " + mname.replace(".weight", "")}

    # embed (depends on previous token's sample)
    L.append({"kind": "embed"})
    mi = 0
    for l, t in enumerate(LAYERS):
        if t == "m":
            pre = f"blocks.{l}.mixer"
            L.append({"kind": "cpu", "name": f"L{l} norm+quant", "dur": c["normq_608"]})
            L.append(gemv(f"{pre}.in_proj.weight"))
            L.append({"kind": "mamba", "layer": l, "mi": mi,
                      "lead": (2 * D_STATE + M_HEADS + M_HEADDIM) / IN_ROWS if pipe else 1.0})
            L.append(gemv(f"{pre}.out_proj.weight"))
            L.append({"kind": "cpu", "name": f"L{l} q10+residual", "dur": c["q10"](D_MODEL) + c["resid_608"],
                      "lead": 0.0 if pipe else 1.0, "tail_frac": 1 / 8})
            mi += 1
        else:
            pre = f"blocks.{l}"
            L.append({"kind": "cpu", "name": f"L{l} norm+quant", "dur": c["normq_608"]})
            L.append(gemv(f"{pre}.wqkv.weight"))
            L.append({"kind": "attn", "layer": l, "lead": (3 * A_HD) / (3 * D_MODEL) if pipe else 1.0})
            L.append(gemv(f"{pre}.wo.weight"))
            L.append({"kind": "cpu", "name": f"L{l} q10+resid+norm2", "dur": c["q10"](D_MODEL) + c["resid_608"] + c["normq_608"],
                      "lead": 0.0 if pipe else 1.0, "tail_abs": c["normq_608"]})
            L.append(gemv(f"{pre}.fc1.weight"))
            L.append({"kind": "cpu", "name": f"L{l} q10+GELU+quant", "dur": c["q10"](MLP) + c["gelu_2432"] + c["actq"](MLP),
                      "lead": 0.0 if pipe else 1.0, "tail_abs": c["actq"](MLP)})
            L.append(gemv(f"{pre}.fc2.weight"))
            L.append({"kind": "cpu", "name": f"L{l} q10+residual", "dur": c["q10"](D_MODEL) + c["resid_608"],
                      "lead": 0.0 if pipe else 1.0, "tail_frac": 1 / 8})
    L.append({"kind": "cpu", "name": "final norm+quant", "dur": c["normq_608"]})
    L.append(gemv("wte.weight"))
    L.append({"kind": "cpu", "name": "logits q10+sample", "dur": c["q10"](VOCAB) + c["sampler"],
              "lead": 0.0 if pipe else 1.0, "tail_abs": 0.5 * c["sampler"]})
    return L


# --------------------------------------------------------------------------
def solve(cfg, time_limit=120.0, workers=16, log=False):
    from ortools.sat.python import cp_model

    c = costs(cfg["costset"], cfg.get("kernel", "v1"))
    if cfg.get("chunk_B"):
        c["chunk_B"] = int(cfg["chunk_B"])
    chain = build_chain(c, cfg)
    NT = 3
    U = int(4.0 * US)          # horizon (us) for one token's relative times
    m = cp_model.CpModel()
    Tp = m.new_int_var(1, U, "T")
    if cfg.get("max_t"):
        m.add(Tp <= int(cfg["max_t"]))
    if cfg.get("fixed_t"):
        m.add(Tp == int(cfg["fixed_t"]))
    res = {"CPU": [], "RSP": [], "PI": [], "SPDMA": []}   # (start0, size, end0, presence or None)
    cum = []  # buffer (start0, end0, demand_KiB, presence)
    nM = len(MATRICES)
    idx = mat_index()

    # ---- pin decisions
    pin = [m.new_bool_var(f"pin{i}") for i in range(nM)]
    if cfg["pins"] == "none":
        for p in pin:
            m.add(p == 0)
    elif cfg["pins"] == "ledger":
        for i, mm in enumerate(MATRICES):
            m.add(pin[i] == (1 if mm[0] in LEDGER_PIN else 0))
    elif isinstance(cfg["pins"], list):
        for i, mm in enumerate(MATRICES):
            m.add(pin[i] == (1 if mm[0] in cfg["pins"] else 0))

    def iv(res_name, s, size, e, pres=None):
        res[res_name].append((s, size, e, pres))

    def task(name, lo=-U, hi=U):
        s = m.new_int_var(lo, hi, name + ".s")
        e = m.new_int_var(lo, hi, name + ".e")
        return s, e

    R = lambda x: int(math.ceil(x))
    info = {"stages": []}
    prev_end = None
    prev_gemv = None   # (s, e, compute_us) of the last GEMV for pipelined consumers
    t0s = None
    chunk_B = c["chunk_B"]
    gemv_vars = {}
    pi_service_terms = []

    def cpu_stage(name, dur, after_e, lead=1.0, tail=None, gem=None):
        s, e = task(name)
        d = R(dur)
        m.add(e == s + d)
        iv("CPU", s, d, e)
        if gem is not None and lead < 1.0:
            gs, ge, gc = gem
            m.add(s >= ge - R((1.0 - lead) * gc))
            m.add(e >= ge + R(min(dur, tail if tail is not None else dur)))
        else:
            m.add(s >= after_e)
        info["stages"].append({"name": name, "res": "CPU", "s": s, "e": e, "dur": d})
        return s, e

    for st in chain:
        k = st["kind"]
        if k == "embed":
            s, e = task("embed", 0, 0)
            m.add(s == 0)
            # PI read of one embedding row unless wte pinned, then CPU decode
            pis, pie = task("embed.pi")
            m.add(pis == 0)
            dpi = R(c["embed_pi"])
            wp = pin[idx["wte.weight"]]
            m.add(pie == pis + dpi).only_enforce_if(wp.Not())
            m.add(pie == pis).only_enforce_if(wp)
            iv("PI", pis, dpi, pie, wp.Not())
            ds, de = task("embed.cpu")
            dd = R(c["embed_cpu"])
            m.add(ds >= pie)
            m.add(de == ds + dd)
            iv("CPU", ds, dd, de)
            info["stages"].append({"name": "embed (PI row + decode)", "res": "PI/CPU", "s": pis, "e": de, "dur": dpi + dd})
            prev_end = de
            t0s = s
            continue
        if k == "cpu":
            if "lead" in st and prev_gemv is not None and st["lead"] < 1.0:
                tail = st.get("tail_abs", st["dur"] * st.get("tail_frac", 1.0))
                s, e = cpu_stage(st["name"], st["dur"], prev_end, st["lead"], tail, prev_gemv)
            else:
                s, e = cpu_stage(st["name"], st["dur"], prev_end)
            prev_end = e
            continue
        if k == "gemv":
            i = st["m"]
            g = c["gemv"][i]
            comp = R(g["gemv_us"])
            s, e = task(st["name"])
            size = m.new_int_var(comp, U, st["name"] + ".size")
            m.add(e == s + size)
            m.add(s >= prev_end)
            # A GEMV window can never exceed its own compute plus one full tile
            # train plus one period of PI queueing: the last chunk lands by
            # ps_first + train, ps_first >= -Tp, and s >= 0.  This is implied by
            # the model but tightens the domain and the LP relaxation.
            m.add(size <= comp + R(g["tile_B"] / c["pi_Bps"] * US) + Tp)
            iv("RSP", s, size, e)
            # SP DMA of the tile rows, inside the GEMV window (double buffer)
            ds, de = task(st["name"] + ".spdma")
            dd = R(g["spdma_us"])
            m.add(de == ds + dd)
            m.add(ds >= s)
            m.add(de <= e)
            iv("SPDMA", ds, dd, de)
            # PI chunks (absent if pinned)
            nb = g["tile_B"]
            nck = max(1, math.ceil(nb / chunk_B))
            prev_pe = None
            notpin = pin[i].Not()
            for ci in range(nck):
                bytes_c = min(chunk_B, nb - ci * chunk_B)
                dpi = R(bytes_c / c["pi_Bps"] * US)
                ps = m.new_int_var(-U, U, f"{st['name']}.pi{ci}.s")
                pe = m.new_int_var(-U, U, f"{st['name']}.pi{ci}.e")
                m.add(pe == ps + dpi)
                m.add(ps >= -Tp)
                m.add(pe <= e)
                iv("PI", ps, dpi, pe, notpin)
                # RSP cannot finish before the last chunk lands plus its share of compute
                m.add(e >= pe + R(comp * (nck - ci) / nck)).only_enforce_if(notpin)
                if prev_pe is not None:
                    m.add(ps >= prev_pe)
                prev_pe = pe
                # buffer occupancy [ps, rel)
                rel = m.new_int_var(-U, U, f"{st['name']}.rel{ci}")
                m.add(rel >= pe)
                m.add(rel >= s + R(comp * (ci + 1) / nck))
                m.add(rel <= e)
                cum.append((ps, rel, math.ceil(bytes_c / 1024), notpin))
            pi_service_terms.append((nck, notpin))
            gemv_vars[st["name"]] = (s, e, size, comp)
            info["stages"].append({"name": st["name"], "res": "RSP", "s": s, "e": e, "dur": size, "comp": comp,
                                   "m": i})
            prev_gemv = (s, e, comp)
            prev_end = e
            continue
        if k == "mamba":
            l = st["layer"]
            opts = ["cpu16", "cpu32", "rsp16"]
            allowed = {"cpu16": True, "cpu32": cfg["allow_cpu32"], "rsp16": cfg["allow_rsp_scan"]}
            if cfg.get("force_scan"):
                allowed = {o: (o == cfg["force_scan"]) for o in opts}
            b = {o: m.new_bool_var(f"L{l}.{o}") for o in opts}
            m.add_exactly_one(b.values())
            for o in opts:
                if not allowed[o]:
                    m.add(b[o] == 0)
            gs, ge, gc = prev_gemv
            outs = m.new_int_var(-U, U, f"L{l}.mix.e")
            lead = st["lead"]
            pre = c["q10"](IN_ROWS) + c["conv_silu"] + c["dt_heads"]
            post = c["swiglu"](D_INNER) + c["normq_1216"]
            # CPU options: one merged CPU stage
            for o in ("cpu16", "cpu32"):
                scan = c["scan_" + o]
                d = R(pre + scan + post)
                s, e = task(f"L{l}.mixer.{o}")
                m.add(e == s + d)
                iv("CPU", s, d, e, b[o])
                if lead < 1.0:
                    m.add(s >= ge - R((1 - lead) * gc)).only_enforce_if(b[o])
                    m.add(e >= ge + R((pre + scan) / M_HEADS + post)).only_enforce_if(b[o])
                else:
                    m.add(s >= ge).only_enforce_if(b[o])
                m.add(outs == e).only_enforce_if(b[o])
                info["stages"].append({"name": f"L{l} mixer CPU ({o}: conv,SiLU,scan,gate,norm)", "res": "CPU",
                                       "s": s, "e": e, "dur": d, "pres": b[o]})
            # RSP option: CPU pre -> RSP scan -> CPU post
            o = "rsp16"
            d1 = R(pre + c["actq"](CONV_CH))
            s1, e1 = task(f"L{l}.rsppre")
            m.add(e1 == s1 + d1)
            iv("CPU", s1, d1, e1, b[o])
            if lead < 1.0:
                m.add(s1 >= ge - R((1 - lead) * gc)).only_enforce_if(b[o])
                m.add(e1 >= ge + R(d1 / M_HEADS)).only_enforce_if(b[o])
            else:
                m.add(s1 >= ge).only_enforce_if(b[o])
            d2 = R(c["scan_rsp"])
            s2, e2 = task(f"L{l}.rspscan")
            m.add(e2 == s2 + d2)
            m.add(s2 >= e1).only_enforce_if(b[o])
            m.add(s2 >= ge).only_enforce_if(b[o])
            iv("RSP", s2, d2, e2, b[o])
            dd = R(c["scan_rsp_spdma"])
            sd, ed = task(f"L{l}.rspscan.dma")
            m.add(ed == sd + dd)
            m.add(sd >= s2 - R(0.05 * d2)).only_enforce_if(b[o])
            m.add(ed <= e2 + R(0.05 * d2)).only_enforce_if(b[o])
            iv("SPDMA", sd, dd, ed, b[o])
            d3 = R(c["q10"](D_INNER) + post)
            s3, e3 = task(f"L{l}.rsppost")
            m.add(e3 == s3 + d3)
            m.add(s3 >= e2).only_enforce_if(b[o])
            iv("CPU", s3, d3, e3, b[o])
            m.add(outs == e3).only_enforce_if(b[o])
            info["stages"].append({"name": f"L{l} mixer pre CPU (conv,SiLU,quant)", "res": "CPU", "s": s1, "e": e1, "dur": d1, "pres": b[o]})
            info["stages"].append({"name": f"L{l} scan RSP INT16", "res": "RSP", "s": s2, "e": e2, "dur": d2, "pres": b[o]})
            info["stages"].append({"name": f"L{l} mixer post CPU (gate,norm)", "res": "CPU", "s": s3, "e": e3, "dur": d3, "pres": b[o]})
            info.setdefault("scan_choice", {})[l] = b
            prev_end = outs
            continue
        if k == "attn":
            l = st["layer"]
            bc = m.new_bool_var(f"L{l}.attn_cpu")
            br = m.new_bool_var(f"L{l}.attn_rsp")
            m.add_exactly_one([bc, br])
            if not cfg["allow_rsp_attn"]:
                m.add(br == 0)
            gs, ge, gc = prev_gemv
            lead = st["lead"]
            outs = m.new_int_var(-U, U, f"L{l}.attn.e")
            d = R(c["attn_pre_cpu"] + c["attn_core_cpu"] + c["actq"](D_MODEL))
            s, e = task(f"L{l}.attn.cpu")
            m.add(e == s + d)
            iv("CPU", s, d, e, bc)
            if lead < 1.0:
                m.add(s >= ge - R((1 - lead) * gc)).only_enforce_if(bc)
                m.add(e >= ge + R(d / A_HEADS + c["actq"](D_MODEL))).only_enforce_if(bc)
            else:
                m.add(s >= ge).only_enforce_if(bc)
            m.add(outs == e).only_enforce_if(bc)
            info["stages"].append({"name": f"L{l} attention CPU (q10,RoPE,KV,QK,softmax,AV,quant)", "res": "CPU",
                                   "s": s, "e": e, "dur": d, "pres": bc})
            d1 = R(c["attn_pre_cpu"] + c["actq"](D_MODEL))
            s1, e1 = task(f"L{l}.attn.rsppre")
            m.add(e1 == s1 + d1)
            iv("CPU", s1, d1, e1, br)
            m.add(s1 >= ge).only_enforce_if(br)
            d2 = R(c["attn_core_rsp"])
            s2, e2 = task(f"L{l}.attn.rsp")
            m.add(e2 == s2 + d2)
            m.add(s2 >= e1).only_enforce_if(br)
            iv("RSP", s2, d2, e2, br)
            d3 = R(c["attn_rsp_extra_cpu"])
            s3, e3 = task(f"L{l}.attn.rsppost")
            m.add(e3 == s3 + d3)
            m.add(s3 >= e2).only_enforce_if(br)
            iv("CPU", s3, d3, e3, br)
            m.add(outs == e3).only_enforce_if(br)
            info["stages"].append({"name": f"L{l} attention core RSP", "res": "RSP", "s": s2, "e": e2, "dur": d2, "pres": br})
            info.setdefault("attn_choice", {})[l] = br
            prev_end = outs
            continue
        raise ValueError(k)

    # token chain ends within the period
    m.add(prev_end <= Tp)
    chain_end = prev_end
    # PI service (issue + ISR) as one floating CPU block per token
    svc = sum(R(c["pi_isr"] * n) * np_ for n, np_ in pi_service_terms)
    svc_max = sum(R(c["pi_isr"] * n) for n, _ in pi_service_terms)
    svs = m.new_int_var(0, U, "pisvc.s")
    svd = m.new_int_var(0, svc_max, "pisvc.d")
    m.add(svd == svc)
    sve = m.new_int_var(0, U, "pisvc.e")
    m.add(sve == svs + svd)
    m.add(sve <= Tp)
    iv("CPU", svs, svd, sve)

    # ---- RAM: base + state + pinned tiles + buffer <= budget
    budget = cfg["budget"]
    buf = m.new_int_var(0, budget // 1024, "bufKiB")
    if cfg["buffer"] != "free":
        m.add(buf == int(cfg["buffer"]) // 1024)
    else:
        m.add(buf >= 2 * chunk_B // 1024)
    state_terms = []
    for l, bmap in info.get("scan_choice", {}).items():
        for o, bv in bmap.items():
            state_terms.append(STATE_B[o] * bv)
    kern = cfg.get("kernel", "v1")
    ram = BASE_FIXED + sum(state_terms) + sum(tile_bytes(MATRICES[i], kern) * pin[i] for i in range(nM)) + buf * 1024
    m.add(ram <= budget)

    # ---- resources across NT token copies (period Tp)
    def shifted(x, k):
        if k == 0:
            return x
        v = m.new_int_var(-U, (NT + 1) * U, "")
        m.add(v == x + k * Tp)
        return v

    for rname, ivs in res.items():
        allv = []
        for k in range(NT):
            for (s, size, e, pres) in ivs:
                sk, ek = shifted(s, k), shifted(e, k)
                if pres is None:
                    allv.append(m.new_interval_var(sk, size, ek, f"{rname}{k}"))
                else:
                    allv.append(m.new_optional_interval_var(sk, size, ek, pres, f"{rname}{k}"))
        m.add_no_overlap(allv)
    cints, cdem = [], []
    for (s, e, dem, pres) in cum:
        size = m.new_int_var(0, 2 * U, "")
        m.add(size == e - s)
        for k in range(NT):
            cints.append(m.new_optional_interval_var(shifted(s, k), size, shifted(e, k), pres, "buf"))
            cdem.append(dem)
    m.add_cumulative(cints, cdem, buf)

    # ---- redundant linear lower bounds (implied by the no-overlaps; help the search bound)
    for rname, ivs in res.items():
        terms = []
        for (s, size, e, pres) in ivs:
            if pres is None:
                terms.append(size)
            elif isinstance(size, int):
                terms.append(size * pres)
        if terms:
            m.add(sum(terms) <= Tp)
    # ---- hints: heuristic decisions (pins, scan/attn placement, GEMV windows)
    # A loaded hint replaces every built-in hint (a variable may be hinted once).
    hint = cfg.get("hint") or {}
    if not cfg.get("load_hint"):
        for i in range(nM):
            m.add_hint(pin[i], 1 if MATRICES[i][0] in hint.get("pinned", []) else 0)
        for l, bmap in info.get("scan_choice", {}).items():
            want = hint.get("scan", {}).get(str(l)) or hint.get("scan", {}).get(l) or "cpu16"
            for o, bv in bmap.items():
                m.add_hint(bv, 1 if o == want else 0)
        for l, bv in info.get("attn_choice", {}).items():
            want = (hint.get("attn") or {}).get(str(l))
            if want is None:
                want = "rsp" if cfg["allow_rsp_attn"] else "cpu"
            m.add_hint(bv, 1 if want == "rsp" else 0)
        # a GEMV window that is just its compute is always feasible; hint it so the
        # first solution does not have to discover the PI/GEMV coupling from scratch
        for name, (gs, ge, gsize, gcomp) in gemv_vars.items():
            m.add_hint(gsize, gcomp)
        m.add_hint(Tp, U // 2)
    if cfg.get("load_hint"):
        hv = json.load(open(cfg["load_hint"]))
        n = 0
        for i, pv in enumerate(m.proto.variables):
            if pv.name and pv.name in hv:
                m.add_hint(m.get_int_var_from_proto_index(i), int(hv[pv.name]))
                n += 1
        print(f"loaded hint {cfg['load_hint']}: {n} vars", file=sys.stderr)
    m.minimize(Tp)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.log_search_progress = log
    t_start = time.time()
    st = solver.solve(m)
    wall = time.time() - t_start
    if st == cp_model.MODEL_INVALID:
        print("MODEL_INVALID:", m.validate(), file=sys.stderr)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": solver.status_name(st), "cfg": cfg}

    V = solver.value
    if cfg.get("dump_hint"):
        names = [pv.name for pv in m.proto.variables]
        dup = {n for n in names if n and names.count(n) > 1}
        hv = {pv.name: V(m.get_int_var_from_proto_index(i))
              for i, pv in enumerate(m.proto.variables) if pv.name and pv.name not in dup}
        json.dump(hv, open(cfg["dump_hint"], "w"))
    out = {
        "cfg": cfg,
        "status": solver.status_name(st),
        "T_us": V(Tp),
        "s_per_token": V(Tp) / US,
        "tok_per_s": US / V(Tp),
        "bound_s": solver.best_objective_bound / US,
        "gap_pct": 100.0 * (V(Tp) - solver.best_objective_bound) / V(Tp),
        "solve_wall_s": round(wall, 1),
        "pinned": [MATRICES[i][0] for i in range(nM) if V(pin[i])],
        "pinned_tile_B": sum(tile_bytes(MATRICES[i], kern) for i in range(nM) if V(pin[i])),
        "buffer_B": V(buf) * 1024,
        "buffer_chunks": V(buf) * 1024 / chunk_B,
        "chain_end_us": V(chain_end),
    }
    out["scan"] = {l: next(o for o, bv in bm.items() if V(bv)) for l, bm in info.get("scan_choice", {}).items()}
    out["attn"] = {l: ("rsp" if V(bv) else "cpu") for l, bv in info.get("attn_choice", {}).items()}
    out["ram_B"] = (BASE_FIXED + sum(STATE_B[o] for o in out["scan"].values()) + out["pinned_tile_B"]
                    + out["buffer_B"])
    streamed = sum(tile_bytes(mm, kern) for mm in MATRICES) - out["pinned_tile_B"]
    out["pi_stream_B"] = streamed
    out["pi_busy_s"] = streamed / c["pi_Bps"]
    # timeline of the token-0 chain
    tl = []
    for sd in info["stages"]:
        if "pres" in sd and not V(sd["pres"]):
            continue
        tl.append({"name": sd["name"], "res": sd["res"], "start_us": V(sd["s"]), "end_us": V(sd["e"]),
                   "busy_us": sd["comp"] if "comp" in sd else sd["dur"]})
    tl.sort(key=lambda r: r["start_us"])
    out["timeline"] = tl
    busy = {"CPU": 0, "RSP": 0, "PI": 0, "SPDMA": 0}
    for rname, ivs in res.items():
        for (s, size, e, pres) in ivs:
            if pres is not None and not V(pres):
                continue
            busy[rname] += V(size) if not isinstance(size, int) else size
    # RSP busy counts compute, not PI-stall stretch
    rsp_compute = sum(r["busy_us"] for r in tl if r["res"] == "RSP")
    busy["RSP_compute"] = rsp_compute
    busy["RSP_stall"] = busy["RSP"] - rsp_compute
    out["busy_us"] = busy
    out["util"] = {k: v / V(Tp) for k, v in busy.items()}
    # critical path attribution along the chain
    cp = {"CPU": 0, "RSP_compute": 0, "RSP_wait_PI": 0, "idle_or_PI": 0}
    last = 0
    for r in tl:
        gap = max(0, r["start_us"] - last)
        cp["idle_or_PI"] += gap
        if r["res"] == "RSP":
            cp["RSP_compute"] += r["busy_us"]
            cp["RSP_wait_PI"] += max(0, (r["end_us"] - r["start_us"]) - r["busy_us"])
        else:
            cp["CPU"] += max(0, r["end_us"] - max(r["start_us"], last))
        last = max(last, r["end_us"])
    cp["tail_to_period"] = V(Tp) - last
    out["critical_path_us"] = cp
    return out


# --------------------------------------------------------------------------
def analytic(cs="central", kernel="v1"):
    c = costs(cs, kernel)
    tot_tile = sum(tile_bytes(mm, kernel) for mm in MATRICES)
    ledger_piB = CODE_TOTAL - 3_132_416 + KV_B + CONV_B + EMBED_ROW_LEDGER
    gemv = sum(g["gemv_us"] for g in c["gemv"])
    cpu_fixed = {
        "norm+quant x11": 11 * c["normq_608"],
        "mamba pre (q10, conv+SiLU, dt) x6": 6 * (c["q10"](IN_ROWS) + c["conv_silu"] + c["dt_heads"]),
        "mamba post (gate, gated norm) x6": 6 * (c["swiglu"](D_INNER) + c["normq_1216"]),
        "scan CPU FP16 x6": 6 * c["scan_cpu16"],
        "scan CPU FP32 x6 (alt)": 6 * c["scan_cpu32"],
        "scan RSP INT16 x6 (alt, RSP)": 6 * c["scan_rsp"],
        "attention CPU x2": 2 * (c["attn_pre_cpu"] + c["attn_core_cpu"] + c["actq"](D_MODEL)),
        "attention RSP core x2 (alt, RSP)": 2 * c["attn_core_rsp"],
        "MLP GELU+quant x2": 2 * (c["q10"](MLP) + c["gelu_2432"] + c["actq"](MLP)),
        "residuals + q10": 10 * (c["q10"](D_MODEL) + c["resid_608"]),
        "logits q10 + sampler": c["q10"](VOCAB) + c["sampler"],
        "embed decode": c["embed_cpu"],
    }
    return {
        "costset": cs,
        "kernel": kernel,
        "layout": RSP_KERNELS[kernel]["layout"],
        "ledger_piB": ledger_piB,
        "ledger_s": ledger_piB / c["pi_Bps"],
        "all_tiles_PI_s": tot_tile / c["pi_Bps"],
        "rsp_gemv_s": gemv / US,
        "rsp_gemv_cyc": sum(gemv_cycles(mm, kernel) for mm in MATRICES),
        "cpu_terms_ms": {k: v / 1000 for k, v in cpu_fixed.items()},
        "scan_cpu16_cyc_per_elt": c["scan_cpu16_per_elt_cyc"],
        "scan_cpu32_cyc_per_elt": c["scan_cpu32_per_elt_cyc"],
        "scan_rsp_ms_per_layer": c["scan_rsp"] / 1000,
        "spdma_total_ms": sum(g["spdma_us"] for g in c["gemv"]) / 1000,
    }


BASE = {"costset": "central", "pipelining": True, "allow_rsp_scan": True, "allow_cpu32": True,
        "allow_rsp_attn": True, "pins": "free", "buffer": "free", "budget": BUDGET_STRICT}


def variants(quick=False):
    V = {}
    asis = dict(BASE, pipelining=False, allow_rsp_scan=False, allow_cpu32=False, allow_rsp_attn=False,
                buffer=LEDGER_STAGE, chunk_B=65_536)
    V["A_asis_ledger_choices"] = dict(asis, pins="ledger", budget=BUDGET_LEDGER)
    V["A_asis_strict"] = dict(asis)
    V["B_contract_opt"] = dict(BASE, allow_rsp_scan=False, allow_rsp_attn=False)
    V["C_full_opt"] = dict(BASE)
    # leave-one-out levers from C_full_opt
    V["C-no_rsp_scan"] = dict(BASE, allow_rsp_scan=False)
    V["C-no_pipelining"] = dict(BASE, pipelining=False)
    V["C-stage256K"] = dict(BASE, buffer=LEDGER_STAGE, chunk_B=65_536)
    V["C-ledger_pins"] = dict(BASE, pins="ledger")
    V["C-no_pins"] = dict(BASE, pins="none")
    V["C_budget8MiB"] = dict(BASE, budget=BUDGET_LEDGER)
    V["C_budget+512K"] = dict(BASE, budget=BUDGET_STRICT + 524_288)
    V["C_chunk64K"] = dict(BASE, chunk_B=65_536)
    for cs in ("low", "high"):
        V[f"A_asis_strict@{cs}"] = dict(V["A_asis_strict"], costset=cs)
        V[f"B_contract_opt@{cs}"] = dict(V["B_contract_opt"], costset=cs)
        V[f"C_full_opt@{cs}"] = dict(V["C_full_opt"], costset=cs)
    V["C-no_rsp_scan@high"] = dict(V["C-no_rsp_scan"], costset="high")
    if quick:
        V = {k: V[k] for k in ("A_asis_strict", "B_contract_opt", "C_full_opt")}
    return V


def verify_inputs(kernel="v1", manifest=None, rsp_json=None):
    assert sum(mm[4] for mm in MATRICES) == CODE_TOTAL
    assert sum(mm[5] for mm in MATRICES) == SCALE_TOTAL
    tot = sum(gemv_cycles(mm, kernel) for mm in MATRICES)
    assert abs(tot - RSP_KERNELS[kernel]["total_cyc"]) < 1, (kernel, tot)
    if kernel == "v2":
        pad = sum(tile_bytes(mm, "v2") - tile_bytes(mm, "v1") for mm in MATRICES)
        assert pad == TIL03_PAD_TOTAL, pad
    assert BASE_FIXED + 1_867_776 + LEDGER_STAGE + SCALE_TOTAL - 8_192 == 5_255_552
    if manifest:
        d = json.load(open(manifest))["tensors"]
        for (n, r, k, b, cb, sb) in MATRICES:
            t = d[n]
            assert t["shape"] == [r, k] and t["bits"] == b and t["code_bytes"] == cb and t["scale_bytes"] == sb, n
    if rsp_json:
        d = json.load(open(rsp_json))["loops"]
        for b in (4, 5, 6):
            assert d[f"{b}b"]["cycles_per_row"] == RSP_KERNELS["v1"]["cyc_per_row"][b]
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pebble_cpsat_result.json")
    ap.add_argument("--manifest")
    ap.add_argument("--rsp-json")
    ap.add_argument("--kernel", choices=("v1", "v2"), default="v2",
                    help="RSP GEMV kernel: v1 = pebble_tile_gemv.S (T64TIL02, invalid RSP code, "
                         "kept for the superseded 2026-12-01 numbers); v2 = pebble_tile_gemv_v2.S (T64TIL03)")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--hint-from", help="previous result JSON to seed the hint from")
    ap.add_argument("--hint-run", help="variant name inside --hint-from")
    ap.add_argument("--log", action="store_true", help="CP-SAT search progress on stderr")
    ap.add_argument("--max-t", type=int, help="upper bound on the period T, microseconds")
    ap.add_argument("--fixed-t", type=int, help="fix the period T (feasibility probe), microseconds")
    ap.add_argument("--dump-hint", help="write the solution as a variable->value hint JSON")
    ap.add_argument("--load-hint", help="seed the search from a --dump-hint JSON")
    a = ap.parse_args()
    verify_inputs(a.kernel, a.manifest, a.rsp_json)
    out = {"schema": "t64.pebble25.cpsat_token_schedule.v1",
           "evidence": "SIM-CPSAT over MEASURED-PHYS + ANALYTIC + SIM-PIPE inputs; no console run",
           "kernel": a.kernel, "layout": RSP_KERNELS[a.kernel]["layout"],
           "terms": TERMS, "ram": dict(RAM, base_fixed=BASE_FIXED, budget_strict=BUDGET_STRICT,
                                       budget_ledger=BUDGET_LEDGER),
           "analytic": {cs: analytic(cs, a.kernel) for cs in ("low", "central", "high")}, "runs": {}}
    print(json.dumps(out["analytic"]["central"], indent=1))
    vs = variants(a.quick)
    if a.only:
        vs = {k: v for k, v in vs.items() if k in a.only}
    hint = None
    if a.hint_from:
        h = json.load(open(a.hint_from))["runs"][a.hint_run]
        hint = {"pinned": h["pinned"], "scan": h["scan"], "attn": h["attn"]}
    for name, cfg in vs.items():
        cfg = dict(cfg, kernel=a.kernel)
        if a.max_t:
            cfg["max_t"] = a.max_t
        if a.fixed_t:
            cfg["fixed_t"] = a.fixed_t
        if a.dump_hint:
            cfg["dump_hint"] = a.dump_hint
        if a.load_hint:
            cfg["load_hint"] = a.load_hint
        if hint:
            cfg["hint"] = hint
        r = solve(cfg, a.time_limit, a.workers, log=a.log)
        out["runs"][name] = r
        if "T_us" in r:
            print(f"{name:28s} {r['status']:8s} T={r['s_per_token']:.4f} s ({r['tok_per_s']:.3f} tok/s) "
                  f"bound={r['bound_s']:.4f} gap={r['gap_pct']:.2f}% pins={len(r['pinned'])} "
                  f"buf={r['buffer_B']:,} scan={''.join(v[0:4]+',' for v in r['scan'].values())} "
                  f"attn={list(r['attn'].values())} util={ {k: round(v, 3) for k, v in r['util'].items()} }",
                  flush=True)
        else:
            print(name, r["status"], flush=True)
        json.dump(out, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
