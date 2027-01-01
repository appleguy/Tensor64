#!/usr/bin/env python3
"""SOL5-calibrated capacity and latency screen for prospective T64-CS candidates.

Outputs are simulator/scenario results, not physical candidate runs. The only
physical calibration used here is the accepted SOL5 L30 decode and the
three-size SOL5 streamed-FFN probe. The table is deliberately labeled
"SIM, SOL5-calibrated, no held-out yet" until W2 physical cases are scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABEL = "SIM, SOL5-calibrated, no held-out yet"
RDRAM_LIMIT = 7_597_480
# Owner 2026-10-19 23:5x: admit rows that slightly exceed memory limits (recover later by optimization or a slight detune).
STRETCH_FRACTION = 0.10
SC64_BYTES = 64 * 1024 * 1024
SC64_RESERVE = 8 * 1024 * 1024
SC64_PAYLOAD_LIMIT = SC64_BYTES - SC64_RESERVE
SD_TARGET_BYTES = 512_000_000
PWD5_B_PER_MS = pwd0.rate("pwd5") / 1000  # PWD0 unless the PWD5 recordings are named
SD_BULK_B_PER_MS = 22_170.0
# 2026-10-19 SD tail v2 MEASURED-PHYS (2026-10-19_sd_tail_probe_physical_results_v1.md, 201,600 reads):
# p50 0.889 ms per random 512 B cart_card_rd_dram read; 8-read token p50 6.93 ms; SD and PI add exactly.
# Previous values (2026-10-17_sd_measured_v1.md): 0.793 / 7.58 / 0.82.
SD_RANDOM_512_MS = 0.889
SD_ENGRAM_H8_RANDOM_MS = 6.93
SD_ENGRAM_H8_CLUSTERED_MS = 0.98
SD_PI_STALL_MS_PER_LOOKUP = 6.93 / 8
# 8.070 ms hw_run_engram_v2 proxy, KEPT so the frozen v3 predictions (2026-10-19) reproduce exactly (test locks). Superseded for new
# evaluations: Engram v2 real compute MEASURED-PHYS 6.674 / 6.685 ms (SOL11, 2026-10-21_sol11_engram_real_physical_results_v1.md),
# compute lane, hidden under PI on PI-bound shapes; recalibrated_simulator_v2.py uses 6.68. Versioned: --engram-calibration sol11.
ENGRAM_E2E_MS = 8.070
ENGRAM_CALIBRATIONS = {"v3-frozen": ENGRAM_E2E_MS, "sol11": 6.68}
MULTI_GROUP_MOE_GAP = ("multi-group MoE (use_moe with n_groups > 1) is a SIM gap in this tool: the expert fetch count, the v2.3 "
                       "prefetch schedule and the expert RDRAM banks assume one group, so PI bytes and ms/token come out too low "
                       "(docs/research_notes/2026-10-21_cdb3_moe_sim_check_v1.md). Use codesign/tools/cdb3_moe_predict_v1.py for "
                       "ms/token; set extensions.sim_gap_ok_multi_group_moe only to read the SDRAM fields.")
# Router GEMV: scalar C CPU GEMV MEASURED-PHYS 4.3 MMAC/s INT8 (ROM 2 v4, 2026-10-19_probe_rom2_physical_results_v1.md);
# top-k comparisons stay an 11 Mop/s ANALYTIC-SCENARIO.
ROUTER_CPU_GEMV_MMAC_S = 4.3
ROUTER_TOPK_MOPS = 11.0
ENGRAM_PI_B = 528
ENGRAM_RDRAM_B = 281_408
BASE_HW_B = 6_498_368
BASE_BLOB_B = 5_554_688
CTX = 128
VOCAB = 8192
D0, NH0, NHKV0, L0, LOOPS0, F0 = 512, 8, 2, 3, 4, 1024
BASE_STAGE_KEYS = ["embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
                   "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax"]
Z80 = 1.2815515655446004
FLOOR_REL = {"embed": .03, "norm": .05, "quant": .05, "gemv": .04, "epilogue": .05,
             "rope": .05, "kvstore": .03, "aquant": .05, "akey": .04, "asoft": .05,
             "aval": .04, "afin": .05, "act": .08, "head": .03, "argmax": .03}
COMMON_REL = .02


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q4_bytes(params: int) -> int:
    """Task-budget convention: packed nibbles plus 2 B per 64 weights."""
    return math.ceil(params / 2) + 2 * math.ceil(params / 64)


def q8_bytes(params: int) -> int:
    return params + 2 * math.ceil(params / 64)


def q2_bytes(params: int) -> int:
    return math.ceil(params / 4) + 2 * math.ceil(params / 64)


def bytes_per_param(fmt: str) -> float:
    return {"INT4": .5 + 2 / 64, "INT4_ROW_SCALE": .5 + 2 / 64,
            "INT8": 1 + 2 / 64, "INT2": .25 + 2 / 64}[fmt]


KERNEL_RATES = {
    "INT4": {"median": 120.7, "lo80": 108.0, "hi80": 134.0, "label": "MEASURED-PHYS baseline + frozen interval", "source": "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"},
    "INT4_ROW_SCALE": {"median": 150.0, "lo80": 115.0, "hi80": 185.0, "label": "ANALYTIC-FROZEN-PREDICTION", "source": "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"},
    "INT8": {"median": 65.0, "lo80": 40.0, "hi80": 105.0, "label": "ANALYTIC-FROZEN-PREDICTION", "source": "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"},
    "INT2": {"median": 145.0, "lo80": 80.0, "hi80": 230.0, "label": "ANALYTIC-FROZEN-PREDICTION", "source": "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"},
}


def _mean(xs: Iterable[float]) -> float:
    vals = list(xs)
    return sum(vals) / len(vals) if vals else 0.0


def _linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = _mean(xs), _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    return my - slope * mx, slope


def base_counts(ffn: int = F0, loops: int = LOOPS0) -> dict[str, Any]:
    """Original e2e-stage-model counts for the measured 3x4 SOL5 geometry."""
    passes = L0 * loops
    mats = [(D0, D0)] * 2 + [(ffn, D0)] * 2 + [(D0, ffn)]
    kv = [(NHKV0 * (D0 // NH0), D0)] * (2 * L0)
    all_mats = mats * passes + kv
    return {
        "passes": passes,
        "attn_calls": passes,
        "mac": sum(r * c for r, c in all_mats),
        "rows": sum(r for r, _ in all_mats),
        "quant_elems": sum(c for _, c in all_mats),
        "norm_blocks": 2 * passes,
        "rope_heads": NH0 * passes + 2 * NHKV0 * L0,
        "act_swiglu_elems": ffn * passes,
        "act_resid_elems": D0 * passes,
        "head": {"mac": VOCAB * D0, "rows": VOCAB, "quant_elems": D0},
    }


def calibrate_sol5(strict_path: Path, resume_path: Path, old_cal_path: Path, stream_path: Path) -> dict[str, Any]:
    """Re-fit the v1 per-stage coefficient form on the SOL5 default physical build."""
    strict = json.loads(strict_path.read_text())
    resume = json.loads(resume_path.read_text())
    old = json.loads(old_cal_path.read_text())
    stream_control = json.loads(stream_path.read_text())
    run = next((r for r in resume if r.get("run") == "video_cached_wait_run2"), None)
    if run is None:
        raise ValueError("SOL5 decoder summary has no video_cached_wait_run2 row")
    prompts = strict["prompts"]
    dec = {s: _mean(p["stage_ms_per_decode_token"].get(s, 0.0) for p in prompts) for s in BASE_STAGE_KEYS}
    pre = {s: _mean(p["stage_ms_per_prefill_token"].get(s, 0.0) for p in prompts) for s in BASE_STAGE_KEYS}
    c = base_counts()
    h = c["head"]
    q_el = pre["quant"] / c["quant_elems"]
    a1, b1, y1 = c["mac"], c["rows"], dec["gemv"]
    a2, b2, y2 = h["mac"], h["rows"], dec["head"]
    det = a1 * b2 - a2 * b1
    A = (y1 * b2 - y2 * b1) / det
    B = (a1 * y2 - a2 * y1) / det
    ratio = old["coefficients"]["act_resid_to_swiglu_elem_cost_ratio"]
    coeff = {
        "quant_ms_per_elem": q_el,
        "gemv_ms_per_mac_A": A,
        "gemv_ms_per_row_B": B,
        "gemv_ms_per_mac_only": dec["gemv"] / c["mac"],
        "gemv_head_ms_per_mac_only": dec["head"] / h["mac"],
        "epi_body_ms_per_row": pre["epilogue"] / c["rows"],
        "epi_head_ms_per_row": (dec["epilogue"] - pre["epilogue"]) / h["rows"],
        "norm_ms_per_block": pre["norm"] / c["norm_blocks"],
        "norm_final_ms": dec["norm"] - pre["norm"],
        "rope_ms_per_head": dec["rope"] / c["rope_heads"],
        "embed_ms_per_pass": dec["embed"] / c["passes"],
        "kvstore_ms_per_layer": dec["kvstore"] / L0,
        "aquant_ms_per_call": dec["aquant"] / c["attn_calls"],
        "akey_ms_per_call": dec["akey"] / c["attn_calls"],
        "aval_ms_per_call": dec["aval"] / c["attn_calls"],
        "afin_ms_per_call": dec["afin"] / c["attn_calls"],
        "asoft_ms_per_call_alpha": 0.0,
        "asoft_ms_per_call_per_ctx_beta": 0.0,
        "act_ms_per_swiglu_elem": dec["act"] / (c["act_swiglu_elems"] + ratio * c["act_resid_elems"]),
        "act_resid_to_swiglu_elem_cost_ratio": ratio,
        "argmax_ms": dec["argmax"],
    }
    # Prefill means are 127-position runs (mean key prefix 64); decode is at context 128.
    points = []
    for p in prompts:
        points.append((64.0, p["stage_ms_per_prefill_token"]["asoft"] / c["attn_calls"]))
        points.append((128.0, p["stage_ms_per_decode_token"]["asoft"] / c["attn_calls"]))
    alpha, beta = _linear_fit([p[0] for p in points], [p[1] for p in points])
    coeff["asoft_ms_per_call_alpha"] = alpha
    coeff["asoft_ms_per_call_per_ctx_beta"] = beta
    pred = predict_stages(coeff, {"d_model": D0, "n_heads": NH0, "n_kv_heads": NHKV0,
                                  "n_physical_layers": L0, "loops": LOOPS0,
                                  "shared_ffn_hidden": F0, "head_rank": None}, CTX)
    stage_means = {s: dec[s] for s in BASE_STAGE_KEYS}
    measured_total = float(strict["mean_ms_per_decoded_token"])
    stage_sum = sum(stage_means.values())
    no_head = sum(v for k,v in pred["stage_ms"].items() if k != "head") + measured_total - stage_sum
    cross_measured = float(stream_control["resident_control_ms"])
    cross_build_adjustment = 10.349
    cross_predicted = no_head + cross_build_adjustment
    return {
        "schema": "tensor64-e2e-stage-primitives-sol5-v1",
        "label": LABEL,
        "code_git_head": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "clock_basis": "raw CP0 Count at nominal 46,875,000 Hz, stage conversion from accepted strict record",
        "training_role": "MEASURED-PHYS calibration source; not held out",
        "sources": {
            "sol5_strict_json": str(strict_path), "sol5_strict_sha256": sha256(strict_path),
            "decoder_analysis_json": str(resume_path), "decoder_analysis_sha256": sha256(resume_path),
            "legacy_sol3_ratio_source": str(old_cal_path), "legacy_sol3_ratio_sha256": sha256(old_cal_path),
            "rom_sha256": strict["rom_sha256"], "sram_sha256": strict["sram_sha256"],
        },
        "training_shape": {"d_model": D0, "n_heads": NH0, "n_kv_heads": NHKV0, "layers": L0,
                           "loops": LOOPS0, "ffn": F0, "context": CTX, "vocab": VOCAB,
                           "prompts": len(prompts), "status": strict["status"]},
        "coefficients": coeff,
        "measured_decode_stage_ms": stage_means,
        "stage_sum_ms": stage_sum,
        "unattributed_ms": measured_total - stage_sum,
        "in_sample_reproduction": {
            "measured_ms": measured_total,
            "stage_predicted_ms": sum(pred["stage_ms"].values()),
            "unattributed_ms": measured_total - stage_sum,
            "predicted_total_ms": sum(pred["stage_ms"].values()) + measured_total - stage_sum,
            "residual_ms": sum(pred["stage_ms"].values()) + measured_total - stage_sum - measured_total,
            "residual_pct": 100 * (sum(pred["stage_ms"].values()) + measured_total - stage_sum - measured_total) / measured_total,
            "within_1pct": abs(sum(pred["stage_ms"].values()) + measured_total - stage_sum - measured_total) <= measured_total * .01,
        },
        "cross_build_consistency": {
            "comparison": "video_stream_run3 resident-only control; no head, older build without cached-ACT overlay",
            "measured_ms": cross_measured,
            "sol5_no_head_ms": no_head,
            "older_build_act_adjustment_ms": cross_build_adjustment,
            "older_build_act_adjustment_source": "docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md",
            "predicted_adjusted_ms": cross_predicted,
            "residual_ms": cross_predicted - cross_measured,
            "residual_pct": 100 * (cross_predicted - cross_measured) / cross_measured,
            "stop_gate": False,
            "source": str(stream_path),
            "source_sha256": sha256(stream_path),
        },
        "validated_feature_range": {"ffn": [1024, 1024], "loops": [4, 4], "ctx_n": [64, 128],
                                    "d_model": [512, 512], "layers": [3, 3],
                                    "n_heads": [8, 8], "n_kv_heads": [2, 2]},
        "held_out": "none; future held-out scoring is reserved for W2 physical runs",
    }


def stage_counts(cfg: dict[str, Any], vocab: int = VOCAB,
                 ffn_branches: list[int] | None = None) -> dict[str, Any]:
    """Per-token stage counts. ffn_branches lists the FFN hidden widths run each pass
    (default: the shared FFN only); each branch adds [(f,d),(f,d),(d,f)] and f SwiGLU
    elements, and every branch after the first adds one residual add of d elements."""
    d = int(cfg["d_model"])
    nh = int(cfg["n_heads"])
    nkv = int(cfg["n_kv_heads"])
    if d % nh:
        raise ValueError("d_model must be divisible by n_heads")
    hd = d // nh
    layers = int(cfg["n_physical_layers"])
    group_loops = cfg.get("loops_per_group")
    groups = int(cfg.get("n_groups", 1))
    loops = int(cfg["loops"])
    if group_loops is None:
        loop_sum = groups * loops
    else:
        if len(group_loops) != groups or any(int(x) < 1 or int(x) > loops for x in group_loops):
            raise ValueError("loops_per_group must contain n_groups integers in [1, loops]")
        loop_sum = sum(map(int, group_loops))
    passes = layers * loop_sum
    f = int(cfg["shared_ffn_hidden"])
    branches = [f] if ffn_branches is None else [int(b) for b in ffn_branches]
    per_pass_mats = [(d, d)] * 2 + [m for b in branches for m in ([(b, d)] * 2 + [(d, b)])]
    group_count = groups
    kv_layers = layers * group_count
    kv_mats = [(nkv * hd, d)] * (2 * kv_layers)
    mats = per_pass_mats * passes + kv_mats
    rank = cfg.get("head_rank")
    head_mats = [(vocab, d)] if rank is None else [(int(rank), d), (vocab, int(rank))]
    headmac = sum(r * c for r, c in head_mats)
    return {
        "passes": passes, "groups": groups, "layers": layers, "attn_calls": passes,
        "mac": sum(r * c for r, c in mats), "rows": sum(r for r, _ in mats),
        "quant_elems": sum(c for _, c in mats),
        "norm_blocks": 2 * passes, "rope_heads": nh * passes + 2 * nkv * kv_layers,
        "act_swiglu_elems": sum(branches) * passes,
        "act_resid_elems": d * passes * len(branches),
        "head": {"mac": headmac, "rows": sum(r for r, _ in head_mats),
                 "quant_elems": d if rank is None else d + int(rank)},
        "kv_units": kv_layers * nkv * hd,
    }


def predict_stages(co: dict[str, float], cfg: dict[str, Any], context: int = CTX,
                   ffn_branches: list[int] | None = None) -> dict[str, Any]:
    c = stage_counts(cfg, ffn_branches=ffn_branches)
    h = c["head"]
    d, nh, nkv = int(cfg["d_model"]), int(cfg["n_heads"]), int(cfg["n_kv_heads"])
    hd = d // nh
    layers = int(cfg["n_physical_layers"])
    stage = {
        "embed": co["embed_ms_per_pass"] * c["passes"] * d / D0,
        "norm": co["norm_ms_per_block"] * c["norm_blocks"] + co["norm_final_ms"] * d / D0,
        "quant": co["quant_ms_per_elem"] * (c["quant_elems"] + h["quant_elems"]),
        "gemv": co["gemv_ms_per_mac_A"] * c["mac"] + co["gemv_ms_per_row_B"] * c["rows"],
        "epilogue": co["epi_body_ms_per_row"] * c["rows"] + co["epi_head_ms_per_row"] * h["rows"],
        "rope": co["rope_ms_per_head"] * c["rope_heads"],
        "kvstore": co["kvstore_ms_per_layer"] * c["kv_units"] / (NHKV0 * (D0 // NH0) * L0),
        "aquant": co["aquant_ms_per_call"] * c["attn_calls"] * d / D0,
        "akey": co["akey_ms_per_call"] * c["attn_calls"] * d / D0,
        "asoft": (co["asoft_ms_per_call_alpha"] + co["asoft_ms_per_call_per_ctx_beta"] * context)
                 * c["attn_calls"] * nh / NH0,
        "aval": co["aval_ms_per_call"] * c["attn_calls"] * d / D0,
        "afin": co["afin_ms_per_call"] * c["attn_calls"] * nh / NH0,
        "act": co["act_ms_per_swiglu_elem"] * (c["act_swiglu_elems"]
             + co["act_resid_to_swiglu_elem_cost_ratio"] * c["act_resid_elems"]),
        "head": co["gemv_ms_per_mac_A"] * h["mac"] + co["gemv_ms_per_row_B"] * h["rows"],
        "argmax": co["argmax_ms"],
    }
    return {"stage_ms": stage, "counts": c}


def _stage_intervals(stage_ms: dict[str, float], extrapolated: bool) -> tuple[dict[str, Any], float, float]:
    rel_factor = 1.35 if extrapolated else 1.0
    details = {}
    rss2 = 0.0
    total = sum(stage_ms.values())
    for name, value in stage_ms.items():
        rel = FLOOR_REL.get(name, .12) * rel_factor
        half = Z80 * rel * value
        rss2 += half * half
        details[name] = {"ms": value, "lo80_ms": max(0.0, value - half), "hi80_ms": value + half,
                         "label": LABEL, "evidence_label": LABEL,
                         "source": "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json",
                         "uncertainty_basis": "SOL5 stage judgment floor; extrapolation widens 35%" if extrapolated else "SOL5 stage judgment floor"}
    half_total = math.sqrt(rss2 + (Z80 * COMMON_REL * total) ** 2)
    return details, max(0.0, total - half_total), total + half_total


def _group_loops(cfg: dict[str, Any]) -> list[int]:
    groups, loops = int(cfg.get("n_groups", 1)), int(cfg["loops"])
    return [loops] * groups if cfg.get("loops_per_group") is None else list(map(int, cfg["loops_per_group"]))


def _stream_core_group_params(cfg: dict[str, Any], geom: dict[str, Any]) -> list[int]:
    """Unique matrix, norm, and loop-embedding parameters in each ping-pong core group."""
    d, layers = geom["d"], geom["layers"]
    matrix_params = (2*d*d + 2*geom["n_kv_heads"]*geom["head_dim"]*d
                     + 3*d*geom["shared_ffn"])
    router_params = d*int(cfg.get("num_experts", 0)) if cfg.get("use_moe") else 0
    return [layers*(matrix_params + router_params + 2*d + loops*d) for loops in _group_loops(cfg)]


def candidate_geometry(candidate: dict[str, Any]) -> dict[str, Any]:
    cfg = candidate["config"]
    d = int(cfg["d_model"]); nh = int(cfg["n_heads"]); nkv = int(cfg["n_kv_heads"])
    hd = d // nh; layers = int(cfg["n_physical_layers"]); loops = int(cfg["loops"])
    groups = int(cfg.get("n_groups", 1)); loop_counts = _group_loops(cfg)
    total_loops = sum(loop_counts)
    f = int(cfg["shared_ffn_hidden"])
    kvdim = nkv * hd
    # Unique resident core weights are per physical group; recurrent loops reuse them.
    attention_per_layer = 2 * d * d + 2 * kvdim * d
    shared_per_layer = 3 * d * f
    norm_and_step = groups * layers * 2 * d + layers * total_loops * d
    core_unique = groups * layers * (attention_per_layer + shared_per_layer) + norm_and_step
    embed = VOCAB * d
    head_rank = cfg.get("head_rank")
    head_extra = 0 if head_rank is None else int(head_rank) * (d + VOCAB)
    router_calls = layers * total_loops if cfg.get("route_mode") == "per_step" else layers * groups
    router_unique = layers * groups * d * int(cfg.get("num_experts", 0)) if cfg.get("use_moe") else 0
    eng = cfg.get("engram_v2")
    eng_table_params = 0 if not eng else sum(map(int, eng["rows"])) * int(eng["heads"]) * int(eng["d_head"])
    eng_proj_params = 0 if not eng else 2 * len(eng["orders"]) * int(eng["heads"]) * int(eng["d_head"]) * d + 2 * d
    extra = candidate.get("extensions", {})
    per_layer_embedding_params = int(extra.get("per_layer_embedding_dim", 0)) * VOCAB * layers
    per_layer_embedding_projection_params = int(extra.get("per_layer_embedding_dim", 0)) * d * layers
    lora_rank = int(extra.get("per_loop_lora_rank", 0))
    lora_per_loop = layers * lora_rank * (7 * d + 3 * f)
    lora_params = lora_per_loop * total_loops
    stream = extra.get("streamed_ffn")
    streamed_params = 0
    if stream:
        banks = layers * total_loops if stream["frequency"] == "per_pass" else layers
        streamed_params = banks * 3 * d * int(stream["hidden"])
    moe_params = 0
    moe_active = 0
    if cfg.get("use_moe"):
        moe_params = layers * groups * int(cfg["num_experts"]) * 3 * d * int(cfg["expert_ffn_hidden"])
        moe_active = layers * total_loops * int(cfg["top_k"]) * 3 * d * int(cfg["expert_ffn_hidden"])
    dense_params = core_unique + embed + head_extra + router_unique + lora_params
    lookup_params = eng_table_params + per_layer_embedding_params + per_layer_embedding_projection_params
    router_active = (router_calls * d * int(cfg.get("num_experts", 0)) if cfg.get("use_moe") else 0)
    stream_active = 0
    if stream:
        stream_active = (layers * total_loops if stream["frequency"] == "per_layer" else layers * total_loops) * 3 * d * int(stream["hidden"])
    return {
        "d": d, "n_heads": nh, "n_kv_heads": nkv, "head_dim": hd, "layers": layers,
        "groups": groups, "total_loops": total_loops, "shared_ffn": f,
        "kv_units": groups * layers * nkv * hd,
        "resident_dense_params": dense_params, "streamed_dense_params": streamed_params,
        "expert_total_params": moe_params, "lookup_table_params": lookup_params,
        "engram_table_params": eng_table_params, "engram_projection_params": eng_proj_params,
        "per_layer_embedding_params": per_layer_embedding_params,
        "per_layer_embedding_projection_params": per_layer_embedding_projection_params,
        "router_calls": router_calls,
        "lora_params": lora_params, "lora_params_per_loop": lora_per_loop,
        "lora_macs_per_loop": lora_per_loop,
        "expert_active_params": moe_active,
        "unique_params": dense_params + streamed_params + moe_params + lookup_params + eng_proj_params,
        "active_params_per_token": ((attention_per_layer + shared_per_layer) * layers * total_loops
                                     + embed + head_extra + router_active + moe_active + lora_params
                                     + stream_active + eng_proj_params + (len(eng["orders"])*int(eng["heads"])*int(eng["d_head"]) if eng else 0)
                                     + (layers * int(extra.get("per_layer_embedding_dim", 0))
                                        + layers * d * int(extra.get("per_layer_embedding_dim", 0)))),
    }


def _int4_kernel_rate(fmt: str) -> float:
    return float(KERNEL_RATES[fmt]["median"])


def _stage_for_candidate(candidate: dict[str, Any], calibration: dict[str, Any], context: int,
                         engram_ms: float = ENGRAM_E2E_MS) -> tuple[dict[str, float], dict[str, Any]]:
    cfg = candidate["config"]
    co = calibration["coefficients"]
    pred = predict_stages(co, cfg, context)
    stage = dict(pred["stage_ms"])
    geom = candidate_geometry(candidate)
    fmt = candidate.get("weight_formats", {}).get("resident", "INT4")
    rate = _int4_kernel_rate(fmt)
    if fmt != "INT4":
        scale = 120.7 / rate
        stage["gemv"] *= scale
        stage["head"] *= scale
    extensions = candidate.get("extensions", {})
    if candidate["config"].get("engram_v2"):
        stage["engram"] = engram_ms
    # Per-layer token embeddings: row fetch is modeled separately as PI and hidden by the token window.
    if extensions.get("per_layer_embedding_dim"):
        e = int(extensions["per_layer_embedding_dim"])
        projection_macs = geom["layers"] * geom["d"] * e
        stage["embedding_projection"] = projection_macs / (120.7 * 1000.0)
    # Per-loop LoRA additions are low-rank GEMVs; stage-model uses the scenario kernel rate.
    if geom["lora_macs_per_loop"]:
        lora_macs = geom["lora_macs_per_loop"] * geom["total_loops"]
        stage["lora_gemv"] = lora_macs / (rate * 1000.0)
    stream = extensions.get("streamed_ffn")
    if stream:
        fmt_s = candidate.get("weight_formats", {}).get("streamed", "INT4")
        f = int(stream["hidden"]); d = geom["d"]
        n_banks = geom["layers"] * geom["total_loops"] if stream["frequency"] == "per_pass" else geom["layers"]
        macs = n_banks * 3 * d * f
        base_rate = _int4_kernel_rate(fmt_s)
        stage["streamed_gemv_lower_bound"] = macs / (base_rate * 1000.0)
    return stage, {"base_counts": pred["counts"], "geometry": geom}


def calibrate_stream(strict_path: Path) -> dict[str, Any]:
    """Fit stage-count and PI/overlap terms to the accepted three-size stream probe."""
    data = json.loads(strict_path.read_text())
    cases = []
    for case in data["cases"]:
        rows = [r for r in data["samples"] if int(r["case"]) == int(case["case"])]
        overlap = [r for r in rows if r["mode"] == "overlap"]
        serial = [r for r in rows if r["mode"] == "serial"]
        avg = lambda rs, key: _mean([int(x[key]) * 1000 / 46_875_000 for x in rs])
        n_ffn = 2 if int(case["case"]) == 3 else 1
        hidden = 4096 if int(case["case"]) in (2, 3) else 2048
        st = {k: avg(overlap, f"kn_{k}_ticks") for k in ("norm", "quant", "gemv", "epilogue", "act")}
        cases.append({
            "case": int(case["case"]), "bytes": int(case["bytes_per_token"]), "hidden": hidden,
            "n_ffn": n_ffn, "params": n_ffn * 3 * D0 * hidden,
            "stage_ms_measured": st, "stage_ms_sum": sum(st.values()),
            "added_ms": float(case["added_ms_per_token"]),
            "resident_slowdown_ms": avg(overlap, "resident_stage_ticks") - avg(serial, "resident_stage_ticks"),
            "prefetch_window_ms": avg(overlap, "prefetch_window_ticks"),
            "serial_dma_ms": float(case["serial_dma_wait_ms"]),
            "residual_wait_ms": float(case["residual_wait_ms"]),
        })
    # Work counts are matched to each instrumented stage. They are distinct from a claim about all CPU cycles.
    def counts(row: dict[str, Any]) -> dict[str, float]:
        f, n = row["hidden"], row["n_ffn"]
        return {"norm": float(n), "quant": float(n * 3 * D0 * f), "gemv": float(n * 3 * D0 * f),
                "epilogue": float(n * (2 * f + D0)), "act": float(n * (f + D0))}
    stage_coeff = {}
    for name in ("norm", "quant", "gemv", "epilogue", "act"):
        x = [counts(c)[name] for c in cases]
        y = [c["stage_ms_measured"][name] for c in cases]
        stage_coeff[name] = {"ms_per_count": sum(a*b for a,b in zip(x,y)) / sum(a*a for a in x),
                             "count_definition": name}
    # CPU per-row/per-element work absent from the five named stream stages.
    for c in cases:
        c["stage_ms_fit"] = {name: stage_coeff[name]["ms_per_count"] * counts(c)[name] for name in stage_coeff}
        c["stage_model_ms"] = sum(c["stage_ms_fit"].values())
        c["other_cpu_ms"] = c["added_ms"] - c["stage_ms_sum"] - c["residual_wait_ms"] - c["resident_slowdown_ms"]
    overhead_slope = sum(c["params"] * c["other_cpu_ms"] for c in cases) / sum(c["params"] ** 2 for c in cases)
    # Fit a PI service rate and setup term from serial wait and observed transfer multiplicity.
    x_bytes, x_transfers, ys = [], [], []
    for c in cases:
        x_bytes.append(c["bytes"]); x_transfers.append(2 if c["case"] == 3 else 1); ys.append(c["serial_dma_ms"])
    # Fixed PWD5 rate is measured independently; the transfer setup is the least-squares intercept at that rate.
    setup = _mean([y - b / PWD5_B_PER_MS for y,b in zip(ys,x_bytes)])
    setup_per_transfer = setup / _mean(x_transfers)
    # Fitted extra resident service time while PI is active, from serial vs overlap stage rows.
    resident_slowdown = sum(c["bytes"] * c["resident_slowdown_ms"] for c in cases) / sum(c["bytes"] ** 2 for c in cases)
    # Residual wait is overrun against the measured prefetch window, with a small fitted arbitration factor.
    overrun = [max(0.0, c["serial_dma_ms"] - c["prefetch_window_ms"]) for c in cases]
    wait_factor = sum(o*c["residual_wait_ms"] for o,c in zip(overrun,cases)) / sum(o*o for o in overrun) if sum(o*o for o in overrun) else 1.0
    loo = []
    for held in cases:
        train = [c for c in cases if c is not held]
        pred_stages = {}
        for name in stage_coeff:
            x = [counts(c)[name] for c in train]; y = [c["stage_ms_measured"][name] for c in train]
            slope = sum(a*b for a,b in zip(x,y)) / sum(a*a for a in x)
            pred_stages[name] = slope * counts(held)[name]
        s_overhead = sum(c["params"] * c["other_cpu_ms"] for c in train) / sum(c["params"]**2 for c in train)
        setup_fit_train = _mean([c["serial_dma_ms"] - c["bytes"] / PWD5_B_PER_MS for c in train]) / _mean(
            [2 if c["case"] == 3 else 1 for c in train])
        setup_train = max(0.0, setup_fit_train)
        train_overrun = [max(0.0, c["bytes"] / PWD5_B_PER_MS
                             + (2 if c["case"] == 3 else 1) * setup_train - c["prefetch_window_ms"]) for c in train]
        wf = (sum(o*c["residual_wait_ms"] for o,c in zip(train_overrun,train)) / sum(o*o for o in train_overrun)
              if sum(o*o for o in train_overrun) else 1.0)
        slowdown_fit = sum(c["bytes"]*c["resident_slowdown_ms"] for c in train) / sum(c["bytes"]**2 for c in train)
        dma = held["bytes"] / PWD5_B_PER_MS + setup_train * (2 if held["case"] == 3 else 1)
        wait = max(0.0, dma - held["prefetch_window_ms"]) * wf
        resident = slowdown_fit * held["bytes"]
        predicted = sum(pred_stages.values()) + s_overhead * held["params"] + wait + resident
        loo.append({"held_out_case": held["case"], "measured_added_ms": held["added_ms"],
                    "predicted_added_ms": predicted, "residual_ms": predicted-held["added_ms"],
                    "residual_pct": 100*(predicted-held["added_ms"])/held["added_ms"],
                    "stage_ms_pred": pred_stages, "cpu_row_element_ms_pred": s_overhead*held["params"],
                    "pi_ms_pred": dma, "transfer_setup_ms_fit_unclamped": setup_fit_train,
                    "transfer_setup_ms_used_for_prediction": setup_train,
                    "residual_wait_ms_pred": wait,
                    "resident_slowdown_ms_pred": resident, "fit_cases": [c["case"] for c in train]})
    return {
        "schema": "tensor64-streamed-ffn-primitives-sol5-v1", "label": LABEL,
        "source": str(strict_path), "source_sha256": sha256(strict_path), "rom_sha256": data["rom_sha256"],
        "rdram_highwater_bytes": data["rdram_accounted_highwater_bytes"],
        "physical_pi_pwd5_bytes_per_ms": PWD5_B_PER_MS,
        "per_transfer_setup_ms_fit": setup_per_transfer,
        "stage_coefficients": stage_coeff,
        "cpu_row_element_overhead_ms_per_weight_param": overhead_slope,
        "resident_slowdown_ms_per_byte": resident_slowdown,
        "residual_wait_overrun_multiplier": wait_factor,
        "physical_cases": cases, "leave_one_out": loo,
        "interpretation": "The 2.07x legacy case-2 miss is an omitted CPU row/element cost plus measured stream stages and residual wait; it is not an RSP GEMV-rate correction. The legacy frozen output is preserved.",
    }


def _engram_spec(mult: float = 1.0) -> dict[str, Any]:
    return {"orders": [2, 3], "heads": 4, "d_head": 64,
            "rows": [round(98_304 * mult), round(163_840 * mult)], "table_bits": 4, "seed": 0}


def _scale_label(mult: float) -> str:
    return str(int(mult)) if float(mult).is_integer() else str(mult).rstrip("0").rstrip(".").replace(".", "p")


def _config(**kw: Any) -> dict[str, Any]:
    cfg = {"d_model": D0, "n_heads": NH0, "n_kv_heads": NHKV0,
           "n_physical_layers": L0, "loops": LOOPS0,
           "loops_per_group": None, "shared_ffn_hidden": F0, "use_moe": False,
           "num_experts": 32, "expert_ffn_hidden": 384, "top_k": 1, "route_mode": "per_step",
           "moe_route_source": "current", "core_resident": True, "n_groups": 1,
           "engram_v2": None, "head_rank": None}
    cfg.update(kw)
    return cfg


def make_candidate(name: str, family: str, config: dict[str, Any], **extra: Any) -> dict[str, Any]:
    obj = {"id": name, "family": family, "config": config,
           "weight_formats": {"resident": "INT4", "streamed": "INT4", "experts": "INT4", "lookup": "INT4"},
           "extensions": {}, "trainer_support": "T64CSConfig fields represented directly",
           "trainer_ready": True}
    obj.update(extra)
    return obj


def generate_candidates() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    r0 = make_candidate("R0", "anchor", _config())
    out.append(r0)
    r0e = make_candidate("R0_engram_1x", "anchor", _config(engram_v2=_engram_spec(1.0)))
    out.append(r0e)
    out.append(make_candidate("R0_engram_1p5x", "lookup", _config(engram_v2=_engram_spec(1.5))))
    # L257 and L258 both inherit the actual L255 1.5x Engram architecture.
    out.append(make_candidate("R1_ffn2048", "anchor", _config(shared_ffn_hidden=2048, engram_v2=_engram_spec(1.5))))
    out.append(make_candidate("R1_ffn2048_dense_only", "anchor", _config(shared_ffn_hidden=2048)))
    out.append(make_candidate("R2_loops6", "anchor", _config(loops=6, engram_v2=_engram_spec(1.5))))
    out.append(make_candidate("R2_loops6_dense_only", "anchor", _config(loops=6)))
    # Resident dense grid; format variants apply frozen kernel-rate scenario predictions.
    for d in (512, 640, 768):
        nh = {512: 8, 640: 10, 768: 12}[d]
        nkv = {512: 2, 640: 2, 768: 3}[d]
        for layers in (3, 4, 6):
            for f in (1024, 1536, 2048):
                for loops in (1, 2, 3, 4):
                    stem = f"dense_d{d}_l{layers}_f{f}_x{loops}"
                    base = _config(d_model=d, n_heads=nh, n_kv_heads=nkv,
                                   n_physical_layers=layers, shared_ffn_hidden=f, loops=loops)
                    for fmt in ("INT4", "INT2"):
                        c = make_candidate(stem+"_"+fmt.lower(), "resident_dense", dict(base),
                                           weight_formats={"resident": fmt, "streamed": fmt, "experts": fmt, "lookup": "INT4"},
                                           scenario="ANALYTIC-FROZEN-PREDICTION" if fmt != "INT4" else LABEL,
                                           needs_trainer_work=["INT2 QAT/runtime/kernel"] if fmt == "INT2" else [])
                        out.append(c)
    # Extra resident INT8 anchors cover the frozen 65 MMAC/s kernel case.
    for anchor in (r0, r1 := out[3], out[5]):
        c = json.loads(json.dumps(anchor)); c["id"] += "_INT8"; c["weight_formats"]["resident"] = "INT8"
        c["scenario"] = "ANALYTIC-FROZEN-PREDICTION"; out.append(c)
    for anchor in (r0, r1, out[5]):
        c = json.loads(json.dumps(anchor)); c["id"] += "_INT4_ROW_SCALE"
        c["weight_formats"]["resident"] = "INT4_ROW_SCALE"
        c["scenario"] = "ANALYTIC-FROZEN-PREDICTION"
        c["needs_trainer_work"] = ["per-row-scale INT4 kernel and exporter"]
        out.append(c)
    # Streamed unshared FFN shapes: trainer ping-pong core plus external streamed banks.
    for f in (512, 1024, 2048):
        for frequency in ("per_layer", "per_pass"):
            for fmt in ("INT4", "INT2"):
                for core_mode in ("resident", "pingpong"):
                    cfg = (_config(shared_ffn_hidden=512, n_groups=1, core_resident=True, loops=3)
                           if core_mode == "resident" else
                           _config(shared_ffn_hidden=512, n_groups=2, core_resident=False,
                                   loops=3, loops_per_group=[3, 3]))
                    out.append(make_candidate(f"stream_f{f}_{frequency}_{fmt.lower()}_{core_mode}", "streamed_ffn", cfg,
                        weight_formats={"resident": "INT4", "streamed": fmt, "experts": fmt, "lookup": "INT4"},
                        extensions={"streamed_ffn": {"hidden": f, "frequency": frequency,
                        "start": "before_layer" if frequency == "per_layer" else "before_previous_pass",
                                                      "reuse_count": sum(_group_loops(cfg)) if frequency == "per_layer" else 1}},
                        needs_trainer_work=["streamed unshared FFN runtime/kernel", "INT2 QAT/runtime/kernel"] if fmt == "INT2" else ["streamed unshared FFN runtime/kernel"]))
    # MoE expert pools share the 56 MiB payload budget with Engram tables.
    sources = ("token_id_hash", "prev_token", "early_layer", "at_layer")
    for experts in (8, 16, 32, 64, 128):
        for ef in (512, 1024):
            for topk in (1, 2):
                for source in sources:
                    for held in (True, False):
                        cfg = _config(shared_ffn_hidden=512, use_moe=True, num_experts=experts,
                                      expert_ffn_hidden=ef, top_k=topk, route_mode="per_layer",
                                      moe_route_source="current" if source in {"at_layer", "token_id_hash"} else source)
                        for fmt in ("INT4", "INT2"):
                            out.append(make_candidate(f"moe_e{experts}_f{ef}_k{topk}_{source}_{'held' if held else 'refetch'}_{fmt.lower()}",
                                "streamed_moe", cfg,
                                weight_formats={"resident": "INT4", "streamed": "INT4", "experts": fmt, "lookup": "INT4"},
                                extensions={"expert_held_across_loops": held, "moe_source_semantics": source},
                                scenario="ANALYTIC-FROZEN-PREDICTION" if fmt == "INT2" or source == "token_id_hash" else LABEL,
                                needs_trainer_work=(((["token_id_hash router implementation"] if source == "token_id_hash" else [])
                                    + (["INT2 QAT/runtime/kernel"] if fmt == "INT2" else [])
                                    + ["physical streamed expert scheduler / load distribution"]))))
    # Lookup-memory alternatives.
    for mult, label in ((1.0, "1x"), (1.5, "1p5x")):
        out.append(make_candidate("lookup_engram_"+label, "lookup", _config(engram_v2=_engram_spec(mult))))
    for layers in (3, 4, 6):
        for edim in (128, 256, 512):
            cfg = _config(n_physical_layers=layers)
            out.append(make_candidate(f"per_layer_embedding_l{layers}_d{edim}", "lookup", cfg,
                extensions={"per_layer_embedding_dim": edim,
                            "lookup_row_bytes_per_token": layers * q4_bytes(edim)},
                needs_trainer_work=["per-layer embeddings", "lookup projection/runtime kernel"]))
    # Stream one whole bank from the 512 MB SD catalog at prompt/topic switch; no per-token SD read is assumed.
    cfg = _config(use_moe=True, num_experts=128, expert_ffn_hidden=512, top_k=1, route_mode="per_layer",
                  moe_route_source="prev_token")
    out.append(make_candidate("sd_topic_bank_512mb_catalog", "sd_staged_bank", cfg,
        extensions={"sd_catalog_bytes": SD_TARGET_BYTES, "sd_stage_bytes_per_switch": 16*1024*1024,
                    "active_bank_bytes": 16*1024*1024, "expert_held_across_loops": False},
        needs_trainer_work=["SD prompt/topic bank selection and staging runtime", "physical SD/PI staging schedule"]))
    # Per-loop low-rank deltas on q/o/gate/up/down; config remains the shared core.
    for rank in (2, 4, 8):
        out.append(make_candidate(f"shared_core_loop_lora_r{rank}", "per_loop_lora", _config(),
                                  extensions={"per_loop_lora_rank": rank},
                                  needs_trainer_work=["per-loop LoRA deltas"]))
    # Family A: move the Engram tables to SD. All sizes use the H=8 unbatched
    # measurement, plus the L110 Engram compute proxy. A clustered 14x variant
    # is a distinct trainer-work scenario using the measured one-sector lookup.
    for mult in (1.5, 3, 6, 9, 12, 14):
        out.append(make_candidate(f"A_engram_sd_{_scale_label(mult)}x", "family_A_engram_sd",
            _config(engram_v2=_engram_spec(mult)),
            extensions={"engram_storage": "sd", "sd_random_reads_per_token": 8,
                        "sd_pi_bus_reads_per_token": 8, "sd_engram_lookup_profile": "unbatched_h8"},
            trainer_ready=True, runtime_needs=["SD Engram lookup path"],
            evidence_note="MEASURED-PHYS H=8 SD/stream interaction; SIM-EXTRAP Engram compute proxy"))
    out.append(make_candidate("A_engram_sd_14x_clustered", "family_A_engram_sd",
        _config(engram_v2=_engram_spec(14)),
        extensions={"engram_storage": "sd", "sd_random_reads_per_token": 1,
                    "sd_pi_bus_reads_per_token": 1, "sd_engram_lookup_profile": "clustered_h8"},
        scenario="ANALYTIC-SCENARIO: locality-preserving Engram hashing",
        trainer_ready=False, runtime_needs=["SD Engram lookup path"],
        needs_trainer_work=["locality-preserving Engram hashing"],
        evidence_note="MEASURED-PHYS clustered H=8 lookup used as an analytic layout scenario"))
    # Family B: resident shared-FFN width sweep, preserving the full tied head.
    for mult, storage in ((1.5, "sdram"), (6.0, "sd")):
        for width in (1152, 1216, 1280, 1344, 1408, 1536):
            ext = {"engram_storage": storage}
            runtime_needs = []
            if storage == "sd":
                ext.update({"sd_random_reads_per_token": 8, "sd_pi_bus_reads_per_token": 8,
                            "sd_engram_lookup_profile": "unbatched_h8"})
                runtime_needs.append("SD Engram lookup path")
            out.append(make_candidate(f"B_resident_f{width}_engram_{_scale_label(mult)}x_{storage}",
                "family_B_resident_width", _config(shared_ffn_hidden=width, engram_v2=_engram_spec(mult)),
                extensions=ext, trainer_ready=True, runtime_needs=runtime_needs,
                evidence_note="SIM-EXTRAP tied-head width and resource accounting"))
    # Family C: held MoE experts on top of SDRAM 1x or SD 6x Engram.
    for mult, storage in ((1.0, "sdram"), (6.0, "sd")):
        for experts in (4, 8, 16, 32, 64):
            for ef in (512, 1024):
                for source in ("prev_token", "at_layer"):
                    for shared in (512, 1024):
                        cfg = _config(shared_ffn_hidden=shared, use_moe=True, num_experts=experts,
                                      expert_ffn_hidden=ef, top_k=1, route_mode="per_layer",
                                      moe_route_source="prev_token" if source == "prev_token" else "current",
                                      engram_v2=_engram_spec(mult))
                        ext = {"engram_storage": storage, "expert_held_across_loops": True,
                               "moe_source_semantics": source}
                        runtime_needs = ["streamed expert scheduling and load distribution"]
                        if storage == "sd":
                            ext.update({"sd_random_reads_per_token": 8, "sd_pi_bus_reads_per_token": 8,
                                        "sd_engram_lookup_profile": "unbatched_h8"})
                            runtime_needs.append("SD Engram lookup path")
                        out.append(make_candidate(
                            f"C_moe_e{experts}_f{ef}_s{shared}_{source}_engram_{_scale_label(mult)}x_{storage}",
                            "family_C_moe_engram", cfg, extensions=ext, trainer_ready=True,
                            runtime_needs=runtime_needs,
                            evidence_note="SIM-EXTRAP expert stream fit and route-window scenario"))
    # Family D: ping-pong core groups with Engram 6x on SD; external per-pass
    # FFN banks are included as explicit needs-trainer-work variants.
    # 3 groups x 2 layers is the MEASURED-PHYS X5 v3 geometry (a 3-slot ring fits RDRAM there).
    for group_loops in ([2, 2], [3, 3], [4, 4], [2, 2, 2], [3, 3, 3]):
        loops = max(group_loops)
        for width in (1024, 1536):
            cfg = _config(shared_ffn_hidden=width, core_resident=False, n_groups=len(group_loops),
                          loops=loops, loops_per_group=list(group_loops),
                          engram_v2=_engram_spec(6.0),
                          **({"n_physical_layers": 2} if len(group_loops) == 3 else {}))
            common_ext = {"engram_storage": "sd", "sd_random_reads_per_token": 8,
                          "sd_pi_bus_reads_per_token": 8, "sd_engram_lookup_profile": "unbatched_h8"}
            label = "_".join(map(str, group_loops))
            base_id = f"D_pingpong_g{label}_f{width}_engram_6x_sd"
            out.append(make_candidate(base_id, "family_D_streamed_core", cfg,
                extensions=dict(common_ext), trainer_ready=True,
                runtime_needs=["SD Engram lookup path", "physical ping-pong core runtime"],
                evidence_note="SIM-EXTRAP ping-pong core PI schedule"))
            for stream_f in (512, 1024):
                out.append(make_candidate(base_id + f"_stream_per_pass_f{stream_f}",
                    "family_D_streamed_core", json.loads(json.dumps(cfg)),
                    extensions={**common_ext, "streamed_ffn": {"hidden": stream_f, "frequency": "per_pass",
                        "start": "before_previous_pass", "reuse_count": 1}},
                    trainer_ready=False,
                    runtime_needs=["SD Engram lookup path", "physical ping-pong core runtime"],
                    needs_trainer_work=["streamed per-pass FFN bank/export/runtime"],
                    evidence_note="SIM-EXTRAP; streamed FFN fitted to three MEASURED-PHYS banks"))
    # v3 variants (SIM v2.3): the measured co-design schedules as separate candidates; originals stay unchanged.
    # Family D: ring slots + cheap-cache (X5 v3 MEASURED-PHYS ring+cpu_read_ranges 492.3 ms vs depth-1 869.7 ms).
    # Family C prev_token: expert slots are never CPU-read, so no per-fetch cache op (cpu_read_range_bytes=0).
    variants: list[dict[str, Any]] = []
    for cand in out:
        if cand["family"] == "family_D_streamed_core":
            v = json.loads(json.dumps(cand)); v["id"] += "_ring_cr"
            v["extensions"].update({"core_stream_policy": "ring", "core_spare_slots": 1,
                                    "cache_maintenance": "cpu_read_ranges", "cpu_read_range_bytes": 8192})
            variants.append(v)
        elif cand["family"] == "family_C_moe_engram" and cand["extensions"].get("moe_source_semantics") == "prev_token":
            v = json.loads(json.dumps(cand)); v["id"] += "_cr"
            v["extensions"].update({"cache_maintenance": "cpu_read_ranges", "cpu_read_range_bytes": 0})
            variants.append(v)
    out.extend(variants)
    return out


def _stream_counts(f: int, n_ffn: int, d: int = D0) -> dict[str, float]:
    return {"norm": float(n_ffn), "quant": float(n_ffn * 3 * d * f),
            "gemv": float(n_ffn * 3 * d * f), "epilogue": float(n_ffn * (2 * f + d)),
            "act": float(n_ffn * (f + d))}


def _stream_cost(candidate: dict[str, Any], stream_fit: dict[str, Any], baseline_window: float,
                 additional_pi_occupancy_ms: float = 0.0) -> dict[str, Any]:
    ext = candidate["extensions"]["streamed_ffn"]
    geom = candidate_geometry(candidate)
    f = int(ext["hidden"]); layers = geom["layers"]
    n_banks = layers * geom["total_loops"] if ext["frequency"] == "per_pass" else layers
    formats = candidate["weight_formats"]
    fmt = formats.get("streamed", "INT4")
    bank_params = n_banks * 3 * geom["d"] * f
    ffn_calls = layers * geom["total_loops"]
    compute_params = ffn_calls * 3 * geom["d"] * f
    bpp = bytes_per_param(fmt)
    pi_bytes = math.ceil(bank_params * bpp)
    transfer_count = n_banks
    # Keep the fitted coefficient for provenance, but do not predict a negative setup cost.
    setup_ms = max(0.0, float(stream_fit["per_transfer_setup_ms_fit"]))
    pi_ms = pi_bytes / PWD5_B_PER_MS + transfer_count * setup_ms + additional_pi_occupancy_ms
    # Each transfer overlaps the preceding physical-layer or recurrent-pass window.
    window_divisor = layers if ext["frequency"] == "per_layer" else layers * geom["total_loops"]
    window = baseline_window / max(1, window_divisor)
    per_bank_ms = ((pi_bytes / max(1, n_banks)) / PWD5_B_PER_MS + setup_ms
                   + additional_pi_occupancy_ms / max(1, n_banks))
    residual = n_banks * max(0.0, per_bank_ms-window) * stream_fit["residual_wait_overrun_multiplier"]
    base_stage = stream_fit["stage_coefficients"]
    counts = _stream_counts(f, ffn_calls, geom["d"])
    stage = {name: base_stage[name]["ms_per_count"] * counts[name] for name in counts}
    if fmt != "INT4":
        stage["gemv"] *= 120.7 / _int4_kernel_rate(fmt)
    stage_sum = sum(stage.values())
    # The stream fixture shows extra CPU row/element bookkeeping beyond its five named stage counters.
    cpu_extra = compute_params * stream_fit["cpu_row_element_overhead_ms_per_weight_param"]
    # PI+resident slowdown is measured separately from the knowledge-layer work.
    resident_slowdown = pi_bytes * stream_fit["resident_slowdown_ms_per_byte"]
    return {"n_banks": n_banks, "bytes_per_token": pi_bytes, "pi_ms": pi_ms,
            "sd_pi_occupancy_ms": additional_pi_occupancy_ms,
            "setup_ms_used_for_prediction": setup_ms,
            "fitted_setup_ms_clamped": setup_ms != float(stream_fit["per_transfer_setup_ms_fit"]),
            "prefetch_window_ms": window,
            "macs_per_token": compute_params,
            "unique_bank_params": bank_params,
            "residual_wait_ms": residual, "stage_ms": stage, "stage_compute_ms": stage_sum,
            "cpu_row_element_ms": cpu_extra, "resident_slowdown_ms": resident_slowdown,
            "added_ms": stage_sum + cpu_extra + resident_slowdown + residual,
            "label": LABEL, "scenario_label": "SIM-EXTRAP: streamed-FFN shapes beyond the three measured banks"}


def _expert_stream_cost(candidate: dict[str, Any], stream_fit: dict[str, Any], baseline_window: float,
                        sd_pi_occupancy_ms: float = 0.0) -> dict[str, Any]:
    """Charge routed expert FFNs with the measured streamed-FFN stage model."""
    cfg, ext = candidate["config"], candidate.get("extensions", {})
    geom = candidate_geometry(candidate)
    d, layers, loops = geom["d"], geom["layers"], geom["total_loops"]
    f, topk = int(cfg["expert_ffn_hidden"]), int(cfg["top_k"])
    n_calls = layers * loops * topk
    params = n_calls * 3 * d * f
    fmt = candidate.get("weight_formats", {}).get("experts", "INT4")
    bpp = bytes_per_param(fmt)
    held = bool(ext.get("expert_held_across_loops", True))
    source = ext.get("moe_source_semantics", cfg.get("moe_route_source", "current"))
    prefetchable = source in {"prev_token", "early_layer", "token_id_hash"}
    # PI traffic loads each held layer expert once per token; prefetched next-token
    # experts add a second live RDRAM bank, not a second steady-state transfer.
    n_transfers = layers * topk if held else layers * loops * topk
    pi_params = n_transfers * 3 * d * f
    pi_bytes = math.ceil(pi_params * bpp)
    rdram_params = (layers * topk * 3 * d * f * (2 if prefetchable else 1)
                    if held else 2 * topk * 3 * d * f)
    stage = stream_fit["stage_coefficients"]
    counts = _stream_counts(f, n_calls, d)
    stage_ms = {name: stage[name]["ms_per_count"] * counts[name] for name in counts}
    int4_rate = _int4_kernel_rate("INT4")
    expert_rate = _int4_kernel_rate(fmt)
    if fmt != "INT4":
        stage_ms["gemv"] *= int4_rate / expert_rate
    setup_ms = max(0.0, float(stream_fit["per_transfer_setup_ms_fit"]))
    pi_ms = pi_bytes / PWD5_B_PER_MS + n_transfers * setup_ms + sd_pi_occupancy_ms
    if source in {"at_layer", "current"}:
        window = 0.0
    elif source == "early_layer":
        window = max(1.0, baseline_window) * max(0.0, 1.0 - 1.0 / max(1, layers * loops))
    else:
        window = max(1.0, baseline_window)
    per_transfer = pi_bytes / max(1, n_transfers) / PWD5_B_PER_MS + setup_ms
    per_transfer += sd_pi_occupancy_ms / max(1, n_transfers)
    wait = n_transfers * max(0.0, per_transfer - window) * stream_fit["residual_wait_overrun_multiplier"]
    stage_sum = sum(stage_ms.values())
    cpu_extra = params * stream_fit["cpu_row_element_overhead_ms_per_weight_param"]
    slowdown = pi_bytes * stream_fit["resident_slowdown_ms_per_byte"]
    return {"n_calls": n_calls, "n_transfers": n_transfers, "params": params,
            "pi_params_per_token": pi_params, "pi_bytes_per_token": pi_bytes,
            "rdram_bank_multiplier": 2 if (held and prefetchable) or not held else 1,
            "rdram_bank_params": rdram_params,
            "pi_ms": pi_ms, "prefetch_window_ms": window, "residual_wait_ms": wait,
            "stage_ms": stage_ms, "stage_compute_ms": stage_sum, "cpu_row_element_ms": cpu_extra,
            "resident_slowdown_ms": slowdown, "sd_pi_occupancy_ms": sd_pi_occupancy_ms,
            "setup_ms_used_for_prediction": setup_ms,
            "fitted_setup_ms_clamped": setup_ms != float(stream_fit["per_transfer_setup_ms_fit"]),
            "added_ms": stage_sum + cpu_extra + slowdown + wait,
            "label": "SIM-EXTRAP; fitted to three MEASURED-PHYS streamed banks",
            "source": "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json"}


# ---------------------------------------------------------------------------
# SIM v2.3 terms (2026-10-19). Fitted by codesign/tools/fit_sim_v23_terms.py from the held-out captures
# listed in codesign/results/sim-v23-fit/terms.json; the held-out X5 b24 and MoE v2.3 sessions are now
# IN-SAMPLE. Every constant here is SIM-FIT from MEASURED-PHYS unless marked ANALYTIC.
# ---------------------------------------------------------------------------
SIM_VERSION = "v2.3"
SIM_V23_FIT_SOURCE = "SIM-FIT from MEASURED-PHYS codesign/results/sim-v23-fit/terms.json"
MAINT_MS_PER_BYTE_X5_HITOPS = 1.1592396634978113e-05   # CPU outside stages / streamed byte (b24 decoded token)
STREAM_STAGE_SLOWDOWN_MS_PER_BYTE = 7.646465218047346e-07   # stage_sum(x5) - stage_sum(ctrl) per streamed byte
MAINT_MS_PER_BYTE_MOE_HITOPS = 3.437392202251269e-06   # MoE unattributed minus pi_wait/router/sd per fetched byte
CPU_HZ = 93_750_000.0
DCACHE_LINE_B = 16
CPU_READ_RANGE_CYCLES_PER_LINE = 4   # ANALYTIC-FROZEN-PREDICTION (hit-invalidate cost per line)
LAYOUT_GUARD = "required: scripts/check_icache_alias.py attention:lrintf must pass"
LAYOUT_RISK_HI_MS = 67.0   # code-layout (I-cache alias) blind spot measured 2026-10-19
CACHE_MAINTENANCE_MODES = ("hitops_x5path", "hitops_moepath", "cpu_read_ranges")


def maintenance_ms(mode: str, bytes_moved: float, transfers: int, read_range_bytes: int = 0,
                   path: str = "x5") -> tuple[float, dict[str, Any]]:
    """CPU cache-maintenance time per token for streamed bytes. Never overlapped with DMA."""
    if mode == "cpu_read_ranges":
        lines = math.ceil(read_range_bytes / DCACHE_LINE_B) * transfers
        ms = lines * CPU_READ_RANGE_CYCLES_PER_LINE / CPU_HZ * 1000.0
        hi_coeff = MAINT_MS_PER_BYTE_X5_HITOPS if path == "x5" else MAINT_MS_PER_BYTE_MOE_HITOPS
        return ms, {"label": "ANALYTIC-FROZEN-PREDICTION", "lines": lines,
                    "hi_side_ms": hi_coeff * bytes_moved,
                    "hi_side_note": "if the fitted CPU time is map_stream_layer rather than cache ops"}
    if mode == "hitops_moepath":
        return MAINT_MS_PER_BYTE_MOE_HITOPS * bytes_moved, {"label": SIM_V23_FIT_SOURCE, "hi_side_ms": 0.0}
    if mode == "hitops_x5path":
        return MAINT_MS_PER_BYTE_X5_HITOPS * bytes_moved, {"label": SIM_V23_FIT_SOURCE, "hi_side_ms": 0.0}
    raise ValueError(f"cache_maintenance must be one of {CACHE_MAINTENANCE_MODES}")


def _core_stream_schedule(layers_per_group: int, loops_per_group: list[int], layer_bytes: float,
                          layer_pass_ms: float, head_ms: float, policy: str = "group_depth1",
                          spare_slots: int = 0, tokens: int = 3, rate_b_per_ms: float = PWD5_B_PER_MS,
                          pre_issue_cpu_ms: float = 0.0, post_fence_cpu_ms: float = 0.0) -> dict[str, Any]:
    """Discrete-event schedule of streamed core layers: one PI DMA in flight, one serial compute timeline.

    Layer-passes run in execution order (for g: for r in loops_per_group[g]: for l in layers_per_group).
    group_depth1 (the b24 ROM, heldout_x5_pingpong_v2/main.c:258-335): slots = layers_per_group; issue layer 0 at group
    start, fence a layer at its pass-0 start then issue the next layer of the group; nothing crosses groups/tokens.
    ring: slots = layers_per_group + spare_slots; loads in first-use order across groups and tokens; load k uses slot
    k mod slots, which frees when its previous occupant finishes its last pass; the next load is issued at a poll point
    (each layer-pass start, right after a fence, token end) if PI is idle and the slot is free.
    pre_issue_cpu_ms (before DMA issue) and post_fence_cpu_ms (after fence) are serial CPU, outside the DMA window.
    Returns the last simulated token (tokens-1)."""
    if policy not in ("group_depth1", "ring"):
        raise ValueError("core_stream_policy must be group_depth1 or ring")
    xfer = layer_bytes / rate_b_per_ms
    L = layers_per_group
    passes = []   # (group, loop, layer, load_id or None)
    load_id = 0
    for g, loops in enumerate(loops_per_group):
        first = load_id
        for r in range(loops):
            for l in range(L):
                passes.append((g, r, l, first + l if r == 0 else None))
        load_id += L
    loads_per_token = load_id
    slots = L + (spare_slots if policy == "ring" else 0)
    t = 0.0
    pi_free = 0.0
    dma: dict[int, tuple[float, float]] = {}   # global load id -> (start, done)
    finish_time: dict[int, float] = {}         # global load id -> time its last pass finished
    next_unissued = 0
    total_loads = tokens * loads_per_token
    token_stats = []

    def issue(k: int) -> None:
        nonlocal t, pi_free
        t += pre_issue_cpu_ms
        start = max(t, pi_free)
        dma[k] = (start, start + xfer)
        pi_free = start + xfer

    def slot_free(k: int) -> bool:
        prev = k - slots
        return prev < 0 or prev in finish_time

    def poll() -> None:
        nonlocal next_unissued
        if policy != "ring":
            return
        if next_unissued < total_loads and pi_free <= t and slot_free(next_unissued):
            issue(next_unissued)
            next_unissued += 1

    for tok in range(tokens):
        t_tok0 = t
        wait_sum = 0.0
        base = tok * loads_per_token
        for i, (g, r, l, lid) in enumerate(passes):
            if policy == "group_depth1":
                if lid is not None and l == 0:
                    issue(base + lid); next_unissued = base + lid + 1
            else:
                poll()
            if lid is not None:
                k = base + lid
                if k not in dma:
                    # not yet issued (ring blocked): issue now, blocking
                    issue(k); next_unissued = max(next_unissued, k + 1)
                done = dma[k][1]
                wait = max(0.0, done - t)
                t += wait; wait_sum += wait
                t += post_fence_cpu_ms
                if policy == "group_depth1":
                    if l + 1 < L:
                        issue(base + lid + 1); next_unissued = base + lid + 2
                else:
                    poll()
            t += layer_pass_ms
            if r == loops_per_group[g] - 1:
                finish_time[base + g * L + l] = t
        poll()
        t += head_ms
        token_stats.append({"token_ms": t - t_tok0, "exposed_wait_ms": wait_sum})
    ev = sorted(v for k, v in dma.items() if k >= (tokens - 1) * loads_per_token)
    busy = sum(b - a for a, b in ev)
    gaps = [max(0.0, ev[i + 1][0] - ev[i][1]) for i in range(len(ev) - 1)]
    last = token_stats[-1]
    n_loads = loads_per_token
    pre_total = pre_issue_cpu_ms * n_loads
    post_total = post_fence_cpu_ms * n_loads
    return {"policy": policy, "slots": slots, "transfer_ms": xfer, "loads_per_token": n_loads,
            "token_ms": last["token_ms"], "exposed_wait_ms": last["exposed_wait_ms"],
            "pi_busy_ms": busy, "pi_idle_gap_ms": sum(gaps), "pi_idle_gaps_ms": gaps,
            "cpu_maintenance_ms": pre_total + post_total,
            "tokens_simulated": tokens, "label": "SIM (discrete-event; PWD5 rate MEASURED-PHYS 14.76 MB/s)"}


def _moe_prefetch_schedule(layers: int, loops: int, fetch_ms: float, fetches_per_layer: int,
                           layer_pass_ms: float, head_ms: float, router_ms_per_layer: float,
                           gen_tokens: int = 3, gap_ms: float = 0.0, maint_per_fetch_ms: float = 0.0) -> dict[str, Any]:
    """v2.3 MoE fence semantics (heldout_c_moe_v1/moe_contract.c + main.c): after layer l's last loop the router
    picks, then each of its fetches is issued (issuing fences the one DMA in flight); a layer whose DMA is
    pending is fenced at its loop 0; the pending DMA is fenced at the token-start boundary; the last generated
    token issues nothing; token 0's fetches were issued in the last (untimed) prefill step.
    Returns mean ms/token of exposed wait over gen_tokens (all fences, time-accurate)."""
    waits = 0.0
    # state at the end of the last prefill step: the last layer's fetch was issued at t=0 and is still in flight
    pending: tuple[int, float] | None = (layers - 1, fetch_ms)   # (layer, done)
    t = gap_ms
    per_token = []
    for j in range(gen_tokens):
        w0 = waits
        if pending is not None:
            w = max(0.0, pending[1] - t); t += w; waits += w; pending = None
        issue_now = j + 1 < gen_tokens
        for r in range(loops):
            for l in range(layers):
                if r == 0 and pending is not None and pending[0] == l:
                    w = max(0.0, pending[1] - t); t += w; waits += w; pending = None
                t += layer_pass_ms
                if r == loops - 1 and issue_now:
                    t += router_ms_per_layer
                    for _ in range(fetches_per_layer):
                        if pending is not None:
                            w = max(0.0, pending[1] - t); t += w; waits += w; pending = None
                        t += maint_per_fetch_ms
                        pending = (l, t + fetch_ms)
        if not issue_now and pending is not None:
            pending = None
        t += head_ms
        per_token.append(waits - w0)
        t += gap_ms
    return {"exposed_wait_ms_per_token": waits / gen_tokens, "per_token_wait_ms": per_token,
            "fetch_ms": fetch_ms, "fetches_per_layer": fetches_per_layer,
            "label": "SIM (discrete-event; PWD5 rate MEASURED-PHYS 14.76 MB/s)"}



_NON_LAYER_KEYS = {"head", "argmax", "pi_wait", "core_pi_wait", "sd_random_read", "engram",
                   "router_cpu_gemv", "router_topk_cpu", "embedding_projection"}


def _layer_compute_ms(stage: dict[str, float]) -> float:
    return sum(v for k, v in stage.items() if k not in _NON_LAYER_KEYS)


def _core_v23_terms(candidate: dict[str, Any], stage: dict[str, float], geom: dict[str, Any],
                    core_pi_bytes: int) -> dict[str, Any]:
    """Streamed-core group terms: discrete-event exposed wait + CPU cache maintenance + stage slowdown."""
    ext, cfg = candidate.get("extensions", {}), candidate["config"]
    layers, groups = geom["layers"], geom["groups"]
    transfers = groups * layers
    total_bytes = float(ext.get("runtime_pi_bytes_per_token") or core_pi_bytes)
    layer_bytes = float(ext.get("core_layer_bytes") or total_bytes / transfers)
    total_bytes = layer_bytes * transfers
    mode = ext.get("cache_maintenance", "hitops_x5path")
    maint_ms, minfo = maintenance_ms(mode, total_bytes, transfers,
                                     int(ext.get("cpu_read_range_bytes", 8192)), path="x5")
    per_transfer = maint_ms / transfers
    pre, post = (0.0, per_transfer) if mode == "cpu_read_ranges" else (per_transfer / 2, per_transfer / 2)
    slowdown = STREAM_STAGE_SLOWDOWN_MS_PER_BYTE * total_bytes
    st = dict(stage); st["core_stream_stage_slowdown"] = slowdown
    passes = layers * geom["total_loops"]
    sched = _core_stream_schedule(layers, _group_loops(cfg), layer_bytes, _layer_compute_ms(st) / passes,
                                  stage.get("head", 0.0) + stage.get("argmax", 0.0),
                                  ext.get("core_stream_policy", "group_depth1"), int(ext.get("core_spare_slots", 0)),
                                  pre_issue_cpu_ms=pre, post_fence_cpu_ms=post)
    return {"stage": {"core_pi_wait": sched["exposed_wait_ms"], "core_cache_maint": maint_ms,
                      "core_stream_stage_slowdown": slowdown},
            "info": {"schedule": sched, "cache_maintenance": mode, "maintenance": minfo,
                     "layer_bytes": layer_bytes, "layer_pass_ms": _layer_compute_ms(st) / passes}}


def _moe_v23_terms(candidate: dict[str, Any], calibration: dict[str, Any], stage: dict[str, float],
                   cost: dict[str, Any], geom: dict[str, Any], context: int, router_ms: float) -> dict[str, Any]:
    """Slot-resident expert compute (SOL5 count model, no stream-fit coefficients) + v2.3 fence event model."""
    cfg, ext = candidate["config"], candidate.get("extensions", {})
    co = calibration["coefficients"]
    formats = candidate.get("weight_formats", {})
    d, layers, loops = geom["d"], geom["layers"], geom["total_loops"]
    f_s, f_e, topk = int(cfg["shared_ffn_hidden"]), int(cfg["expert_ffn_hidden"]), int(cfg["top_k"])
    dense = predict_stages(co, cfg, context)["stage_ms"]
    with_experts = predict_stages(co, cfg, context, [f_s] + [f_e] * topk)["stage_ms"]
    delta = {k: with_experts[k] - dense[k] for k in dense}
    efmt = formats.get("experts", "INT4")
    out = {"expert_gemv": delta["gemv"] * _int4_kernel_rate("INT4") / _int4_kernel_rate(efmt),
           "expert_ffn_other": sum(v for k, v in delta.items() if k != "gemv")}
    held = bool(ext.get("expert_held_across_loops", True))
    source = ext.get("moe_source_semantics", cfg.get("moe_route_source", "current"))
    fetch_bytes = math.ceil(3 * d * f_e * bytes_per_param(efmt))
    fetches_per_layer = topk if held else loops * topk
    fetches = layers * fetches_per_layer
    mode = ext.get("cache_maintenance", "hitops_moepath")
    maint_ms, minfo = maintenance_ms(mode, fetch_bytes * fetches, fetches,
                                     int(ext.get("cpu_read_range_bytes", 0)), path="moe")
    out["expert_cache_maint"] = maint_ms
    info: dict[str, Any] = {"fetch_bytes": fetch_bytes, "fetches_per_token": fetches, "cache_maintenance": mode,
                            "maintenance": minfo, "source": source, "held": held}
    if held and source == "prev_token":
        comp = _layer_compute_ms({**stage, **out})
        sched = _moe_prefetch_schedule(layers, loops, fetch_bytes / PWD5_B_PER_MS, fetches_per_layer,
                                       comp / (layers * loops), stage.get("head", 0.0) + stage.get("argmax", 0.0),
                                       router_ms / layers, int(ext.get("generated_tokens", 3)),
                                       maint_per_fetch_ms=maint_ms / max(1, fetches))
        out["pi_wait"] = stage.get("pi_wait", 0.0) + sched["exposed_wait_ms_per_token"]
        info["schedule"] = sched
    else:
        out["pi_wait"] = stage.get("pi_wait", 0.0) + cost["residual_wait_ms"]
        info["schedule"] = "legacy window formula (not prev_token / not held): no v2.3 fence semantics for this variant"
    return {"stage": out, "info": info}


def evaluate_candidate(candidate: dict[str, Any], calibration: dict[str, Any], stream_fit: dict[str, Any],
                       context: int = CTX, kernel_override: dict[str, Any] | None = None,
                       sim_version: str | None = None, engram_calibration: str = "v3-frozen") -> dict[str, Any]:
    sim_version = sim_version or SIM_VERSION
    engram_ms = ENGRAM_CALIBRATIONS[engram_calibration]
    if sim_version not in ("v2.2", "v2.3"):
        raise ValueError("sim_version must be v2.2 (frozen predictions) or v2.3")
    v23 = sim_version == "v2.3"
    cfg = candidate["config"]
    multi_group_moe = bool(cfg.get("use_moe")) and int(cfg.get("n_groups", 1)) > 1
    if multi_group_moe and not candidate.get("extensions", {}).get("sim_gap_ok_multi_group_moe"):
        raise ValueError(MULTI_GROUP_MOE_GAP)
    extrap = (int(cfg["d_model"]) != D0 or int(cfg["n_physical_layers"]) != L0
              or int(cfg["loops"]) != LOOPS0 or int(cfg["shared_ffn_hidden"]) != F0
              or bool(candidate.get("scenario")))
    stage, counts_info = _stage_for_candidate(candidate, calibration, context, engram_ms)
    geom = counts_info["geometry"]
    formats = candidate.get("weight_formats", {})
    ext = candidate.get("extensions", {})
    engram = cfg.get("engram_v2")
    engram_storage = ext.get("engram_storage", "sdram") if engram else None
    sd_engram = bool(engram and engram_storage == "sd")
    sd_random_reads = int(ext.get("sd_random_reads_per_token", 0))
    sd_bus_reads = int(ext.get("sd_pi_bus_reads_per_token", 0))
    sd_pi_occupancy_ms = sd_bus_reads * SD_PI_STALL_MS_PER_LOOKUP if sd_engram else 0.0
    if kernel_override:
        rate = float(kernel_override["rate_mmac_s"])
        base_rate = 120.7
        stage["gemv"] *= base_rate / rate
        stage["head"] *= base_rate / rate
    # Remove the stream lower-bound placeholder: the calibrated stream model replaces it.
    stage.pop("streamed_gemv_lower_bound", None)
    stream = candidate.get("extensions", {}).get("streamed_ffn")
    stream_cost = None
    expert_stream_cost = None
    pi_bytes = 0
    if stream:
        base_window = max(1.0, sum(stage.values()) - stage.get("head", 0))
        stream_cost = _stream_cost(candidate, stream_fit, base_window,
                                   sd_pi_occupancy_ms if sd_engram else 0.0)
        stage["streamed_ffn_compute"] = stream_cost["stage_compute_ms"] + stream_cost["cpu_row_element_ms"]
        stage["streamed_resident_slowdown"] = stream_cost["resident_slowdown_ms"]
        stage["pi_wait"] = stream_cost["residual_wait_ms"]
        pi_bytes += stream_cost["bytes_per_token"]
    expert_macs = 0
    if cfg.get("use_moe"):
        topk, n_experts = int(cfg["top_k"]), int(cfg["num_experts"])
        source = ext.get("moe_source_semantics", cfg.get("moe_route_source", "current"))
        expert_stream_cost = _expert_stream_cost(candidate, stream_fit,
            max(1.0, sum(stage.values()) - stage.get("head", 0)),
            sd_pi_occupancy_ms if sd_engram and not stream else 0.0)
        pi_bytes += expert_stream_cost["pi_bytes_per_token"]
        expert_macs = expert_stream_cost["params"]
        router_calls = geom["router_calls"]
        router_gemv_ms = router_calls * geom["d"] * n_experts / (ROUTER_CPU_GEMV_MMAC_S * 1000.0)
        router_topk_ms = router_calls * n_experts * topk / (ROUTER_TOPK_MOPS * 1000.0)
        if not v23:
            stage["expert_gemv"] = expert_stream_cost["stage_ms"]["gemv"]
            stage["expert_stream_cpu"] = (expert_stream_cost["stage_compute_ms"]
                                           - expert_stream_cost["stage_ms"]["gemv"]
                                           + expert_stream_cost["cpu_row_element_ms"])
            stage["expert_resident_slowdown"] = expert_stream_cost["resident_slowdown_ms"]
            stage["pi_wait"] = stage.get("pi_wait", 0.0) + expert_stream_cost["residual_wait_ms"]
        else:
            moe_v23 = _moe_v23_terms(candidate, calibration, stage, expert_stream_cost, geom, context,
                                     router_gemv_ms + router_topk_ms)
            stage.update(moe_v23["stage"])
            expert_stream_cost["v23"] = moe_v23["info"]
        stage["router_cpu_gemv"] = router_gemv_ms
        stage["router_topk_cpu"] = router_topk_ms
    # Per-layer embedding row fetches use the same PWD5 bus and are assumed to prefetch at token start.
    if ext.get("per_layer_embedding_dim"):
        pi_bytes += int(ext["lookup_row_bytes_per_token"])
        lookup_wait = max(0.0, pi_bytes/PWD5_B_PER_MS - max(stage.values()))
        stage["pi_wait"] = stage.get("pi_wait", 0.0)+lookup_wait
    if engram:
        if not sd_engram:
            pi_bytes += ENGRAM_PI_B
        stage["pi_wait"] = stage.get("pi_wait", 0.0)
    # SD catalog is staged in bulk on prompt/topic changes, never treated as per-token random I/O.
    sd_bytes = int(ext.get("sd_catalog_bytes", 0))
    sd_switch_bytes = int(ext.get("sd_stage_bytes_per_switch", 0))
    sd_switch_ms = sd_switch_bytes / SD_BULK_B_PER_MS if sd_switch_bytes else 0.0
    if sd_random_reads:
        if sd_engram:
            # The point values are the measured H=8 token-step costs; SD and PI do not overlap.
            stage["sd_random_read"] = (SD_ENGRAM_H8_CLUSTERED_MS
                if ext.get("sd_engram_lookup_profile") == "clustered_h8" else SD_ENGRAM_H8_RANDOM_MS)
        else:
            stage["sd_random_read"] = sd_random_reads * SD_RANDOM_512_MS
    if engram:
        # E2E lookup cost was physically measured on L110; applying it here is an extrapolated proxy.
        stage["engram"] = engram_ms
    geom = candidate_geometry(candidate)
    core_pi_bytes = 0
    core_pi_occupancy_ms = 0.0
    core_v23 = None
    if not cfg.get("core_resident", True):
        core_group_params = _stream_core_group_params(cfg, geom)
        n_core_transfers = max(1, len(core_group_params))
        core_pi_bytes = math.ceil(sum(core_group_params) * bytes_per_param(formats.get("resident", "INT4")))
        if sd_engram and not stream and not cfg.get("use_moe") and not v23:
            core_pi_occupancy_ms = sd_pi_occupancy_ms
        setup_ms = max(0.0, float(stream_fit["per_transfer_setup_ms_fit"]))
        window = max(1.0, sum(stage.values()) - stage.get("head", 0)) / n_core_transfers
        transfer_ms = (core_pi_bytes / n_core_transfers / PWD5_B_PER_MS + setup_ms
                       + core_pi_occupancy_ms / n_core_transfers)
        stage["core_pi_wait"] = n_core_transfers * max(0.0, transfer_ms - window) * stream_fit[
            "residual_wait_overrun_multiplier"]
        if v23:
            core_v23 = _core_v23_terms(candidate, stage, geom, core_pi_bytes)
            stage.pop("core_pi_wait")
            stage.update(core_v23["stage"])
    stream_macs = stream_cost["macs_per_token"] if stream_cost else 0
    lora_macs = geom["lora_macs_per_loop"] * geom["total_loops"]
    embedding_projection_macs = geom["per_layer_embedding_projection_params"]
    resident_body_macs = counts_info["base_counts"]["mac"]
    head_macs = counts_info["base_counts"]["head"]["mac"]
    rsp_gemv_macs = resident_body_macs + head_macs + stream_macs + expert_macs + lora_macs + embedding_projection_macs
    stage_details, lo_stage, hi_stage = _stage_intervals(stage, extrap)
    for key, detail in stage_details.items():
        if key in {"streamed_ffn_compute", "streamed_resident_slowdown", "pi_wait"} and stream_cost:
            detail["evidence_label"] = ("SIM-EXTRAP / ANALYTIC-FROZEN-PREDICTION; fitted stream plus INT2 rate"
                                         if formats.get("streamed") == "INT2" else
                                         "SIM-EXTRAP; fitted to three MEASURED-PHYS streamed banks")
            detail["source"] = "video_stream_run3/strict.json"
        elif key == "pi_wait" and expert_stream_cost and not v23:
            detail["evidence_label"] = "SIM-EXTRAP; fitted to three MEASURED-PHYS streamed banks"
            detail["source"] = "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json"
        elif key == "expert_gemv" and formats.get("experts") in {"INT2", "INT8", "INT4_ROW_SCALE"}:
            detail["evidence_label"] = "ANALYTIC-FROZEN-PREDICTION"
            detail["source"] = "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"
        elif key in {"router_cpu_gemv", "router_topk_cpu", "expert_route_cpu"}:
            detail["evidence_label"] = "SIM-EXTRAP / ANALYTIC-SCENARIO"
            detail["source"] = "candidate geometry and frozen source rates; no held-out physical case"
        elif key in {"embedding_projection", "lora_gemv"}:
            detail["evidence_label"] = "LOWER BOUND (pure MAC)"
            detail["source"] = "candidate geometry and frozen INT4 rate; CPU/epilogue costs omitted"
        elif key in {"expert_gemv", "expert_stream_cpu", "expert_resident_slowdown"} and not v23:
            detail["evidence_label"] = "SIM-EXTRAP; fitted to three MEASURED-PHYS streamed banks"
            detail["source"] = "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json"
        elif v23 and key in {"core_pi_wait", "core_cache_maint", "core_stream_stage_slowdown", "expert_cache_maint"}:
            detail["evidence_label"] = ("ANALYTIC-FROZEN-PREDICTION" if key == "core_cache_maint" and ext.get("cache_maintenance") == "cpu_read_ranges"
                                        else "SIM-FIT from MEASURED-PHYS (b24 X5 + MoE v2.3 captures; in-sample)"
                                        if key != "core_pi_wait" else "SIM discrete-event schedule; PWD5 rate MEASURED-PHYS")
            detail["source"] = "codesign/results/sim-v23-fit/terms.json"
        elif v23 and key in {"expert_ffn_other", "expert_gemv"}:
            detail["evidence_label"] = "SIM-EXTRAP SOL5 count model (compute-matched branch counts)"
            detail["source"] = "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json"
        elif key == "pi_wait" and v23 and expert_stream_cost and "v23" in expert_stream_cost:
            detail["evidence_label"] = "SIM discrete-event v2.3 fence semantics; PWD5 rate MEASURED-PHYS"
            detail["source"] = "benchmarks/n64/heldout_c_moe_v1/moe_contract.c"
        elif key == "core_pi_wait":
            detail["evidence_label"] = "SIM-EXTRAP; measured PWD=5 PI rate and fitted setup/overrun"
            detail["source"] = "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json"
        elif formats.get("resident") in {"INT8", "INT2", "INT4_ROW_SCALE"} and key in {"gemv", "head"}:
            detail["evidence_label"] = "ANALYTIC-FROZEN-PREDICTION"
            detail["source"] = "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"
        elif kernel_override and key in {"gemv", "head"}:
            detail["evidence_label"] = "ANALYTIC-FROZEN-PREDICTION"
            detail["source"] = "docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"
        elif key == "engram":
            if engram_calibration == "sol11":
                detail["evidence_label"] = "SIM from MEASURED-PHYS SOL11 real Engram v2 compute (6.674 g3l2 / 6.685 g5l2 ms)"
                detail["source"] = "docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md"
            else:
                detail["evidence_label"] = "SIM-EXTRAP from MEASURED-PHYS L110 Engram E2E"
                detail["source"] = "docs/research_notes/2026-10-15_engram_e2e_integration_v1.md"
        elif key == "sd_random_read":
            detail["evidence_label"] = ("MEASURED-PHYS H=8 unbatched/clustered token-step cost"
                                         if sd_engram else "MEASURED-PHYS 512 B p50 latency; synchronous scenario count")
            detail["source"] = "docs/research_notes/2026-10-17_sd_measured_v1.md"
    total = sum(stage.values()) + calibration.get("unattributed_ms", 0.0)
    # Extra non-stage timing is carried as an explicit calibrated residual, not assigned to a CPU resource.
    interval_extra = Z80 * .02 * total
    lo, hi = max(0.0, lo_stage + calibration.get("unattributed_ms", 0.0)-interval_extra), hi_stage+calibration.get("unattributed_ms", 0.0)+interval_extra
    rate_specs = {k: KERNEL_RATES.get(v, KERNEL_RATES["INT4"]) for k,v in formats.items() if k in {"resident","streamed","experts"}}
    if kernel_override:
        rate_specs["resident"] = {"median":float(kernel_override["rate_mmac_s"]),
                                   "lo80":float(kernel_override.get("lo80_mmac_s",kernel_override["rate_mmac_s"])),
                                   "hi80":float(kernel_override.get("hi80_mmac_s",kernel_override["rate_mmac_s"])),
                                   "label":"ANALYTIC-FROZEN-PREDICTION",
                                   "source":"docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md"}
    # Frozen kernel-rate endpoints are propagated through the GEMV portions of the schedule.
    med_rate = rate_specs.get("resident", KERNEL_RATES["INT4"])
    resident_gemv = stage.get("gemv",0)+stage.get("head",0)
    low_time = total - resident_gemv + resident_gemv * med_rate["median"] / med_rate["hi80"]
    high_time = total - resident_gemv + resident_gemv * med_rate["median"] / med_rate["lo80"]
    if stream_cost:
        stream_spec=rate_specs.get("streamed",KERNEL_RATES["INT4"])
        stream_gemv=stream_cost["stage_ms"].get("gemv",0.0)
        low_time += stream_gemv * (stream_spec["median"]/stream_spec["hi80"]-1)
        high_time += stream_gemv * (stream_spec["median"]/stream_spec["lo80"]-1)
    if cfg.get("use_moe") and "expert_gemv" in stage:
        expert_spec=rate_specs.get("experts",KERNEL_RATES["INT4"])
        low_time += stage["expert_gemv"] * (expert_spec["median"]/expert_spec["hi80"]-1)
        high_time += stage["expert_gemv"] * (expert_spec["median"]/expert_spec["lo80"]-1)
    lo=min(lo,low_time); hi=max(hi,high_time)
    layout_risk = 0.0
    if v23:
        # cpu_read_ranges prices hit-invalidate of only the CPU-read sub-ranges; the fitted CPU time may instead be
        # map_stream_layer, so the hitops coefficient is carried on the hi side.
        for info in ((core_v23["info"]["maintenance"] if not cfg.get("core_resident", True) else {}),
                     (expert_stream_cost.get("v23", {}).get("maintenance", {}) if expert_stream_cost else {})):
            hi += float(info.get("hi_side_ms", 0.0))
        layout_risk = 0.0 if ext.get("layout_guard_pass") else LAYOUT_RISK_HI_MS
        hi += layout_risk
    # Model compute resource partition for Amdahl shares.
    streamed_gemv_time = stream_cost["stage_ms"].get("gemv", 0.0) if stream_cost else 0.0
    rsp_gemv_head = (stage.get("gemv", 0)+stage.get("head", 0)+stage.get("expert_gemv", 0)
                     + stage.get("lora_gemv", 0) + streamed_gemv_time)
    rsp_attention = stage.get("akey", 0)+stage.get("aval", 0)
    pi_wait = (stage.get("pi_wait", 0) + stage.get("streamed_resident_slowdown", 0.0)
               + stage.get("expert_resident_slowdown", 0.0) + stage.get("core_pi_wait", 0.0))
    cpu = total - rsp_gemv_head - rsp_attention - pi_wait
    # Memory accounting is anchored to the measured SOL5 high-water; deltas are analytic.
    baseline_dense_params = candidate_geometry(make_candidate("base", "x", _config()))["resident_dense_params"]
    current_dense_params = geom["resident_dense_params"]
    resident_fmt = formats.get("resident", "INT4")
    new_weight_bytes = current_dense_params * bytes_per_param(resident_fmt)
    base_param_bytes = baseline_dense_params * bytes_per_param("INT4")
    rdram_rest = BASE_HW_B - BASE_BLOB_B
    scratch_delta = max(0, geom["d"]*max(0, geom["d"]-D0)//8) + max(0, (int(cfg["shared_ffn_hidden"])-F0)*12*geom["layers"])
    kv_delta = max(0, geom["kv_units"]*CTX*2 - L0*NHKV0*(D0//NH0)*CTX*2)
    core_bank_bytes = 0
    if not cfg.get("core_resident", True):
        # One current core group plus one prefetch group if the safety limit permits.
        group_params = _stream_core_group_params(cfg, geom)
        core_bank_bytes = math.ceil(max(group_params) * bytes_per_param(resident_fmt))
        # Streaming groups replace the all-groups resident core portion.
        head_params = VOCAB*geom["d"] + (int(cfg["head_rank"])*(geom["d"]+VOCAB) if cfg.get("head_rank") else 0)
        head_bytes = math.ceil(head_params*bytes_per_param(resident_fmt))
        base_without_weights = rdram_rest + scratch_delta + kv_delta
        double_fits = (base_without_weights + 2*core_bank_bytes + head_bytes
                       + (ENGRAM_RDRAM_B if engram and not sd_engram else 0)) <= RDRAM_LIMIT
        buffers = 2 if double_fits else 1
        weight_bytes_rdram = buffers*core_bank_bytes + head_bytes
        if ext.get("core_stream_policy", "group_depth1") == "ring":
            # Ring ROM allocates layers_per_group + spare per-layer slots (X5 v3 receipt: 3 x 1,131,008 B).
            # stream_buffer_bank_count / stream_double_buffer_fits are then reported in per-layer slots / whether
            # the ring has at least one spare slot beyond one group's layers.
            ring_layers = geom["layers"]
            ring_layer_bytes = float(ext.get("core_layer_bytes") or core_bank_bytes / ring_layers)
            buffers = ring_layers + int(ext.get("core_spare_slots", 0))
            double_fits = int(ext.get("core_spare_slots", 0)) >= 1
            weight_bytes_rdram = math.ceil(buffers * ring_layer_bytes) + head_bytes
    else:
        double_fits = True; buffers = 0; weight_bytes_rdram = math.ceil(new_weight_bytes)
    stream_buffers = 0
    if stream:
        stream_buffers = math.ceil(3*geom["d"]*int(stream["hidden"])*bytes_per_param(formats.get("streamed", "INT4")))
    expert_bank = 0
    if cfg.get("use_moe"):
        expert_bank_params = expert_stream_cost["rdram_bank_params"]
        expert_bank = expert_bank_params * bytes_per_param(formats.get("experts", "INT4"))
        info23 = expert_stream_cost.get("v23")
        if v23 and info23 and info23["held"] and info23["source"] == "prev_token":
            # v2.3 ROM semantics: the next token's expert refills the same per-layer slot after its last use
            # (no second live bank); measured 6,480,792 B high-water vs 6,504,896 B here (+0.4%).
            expert_bank = info23["fetch_bytes"] * info23["fetches_per_token"]
    if cfg.get("core_resident", True):
        # Preserve the measured SOL5 serialized-image anchor; scale only shape deltas.
        weight_bytes_rdram = BASE_BLOB_B + math.ceil(new_weight_bytes - base_param_bytes)
    rdram = (rdram_rest + weight_bytes_rdram + scratch_delta + kv_delta
             + (ENGRAM_RDRAM_B if engram and not sd_engram else 0) + stream_buffers + math.ceil(expert_bank))
    rdram_components = {"system_and_unattributed_base": int(rdram_rest),
        "resident_weight_image_or_head_and_core_banks": int(weight_bytes_rdram),
        "scratch_delta": int(scratch_delta), "kv_delta": int(kv_delta),
        "engram_rdram_workspace": int(ENGRAM_RDRAM_B if engram and not sd_engram else 0),
        "streamed_ffn_buffer": int(stream_buffers), "expert_route_banks": int(math.ceil(expert_bank))}
    # Entire model payload competes with the 8 MiB code/ROM reserve.
    payload = (geom["resident_dense_params"]*bytes_per_param(resident_fmt)
               + geom["streamed_dense_params"]*bytes_per_param(formats.get("streamed", "INT4"))
               + geom["expert_total_params"]*bytes_per_param(formats.get("experts", "INT4"))
               + geom["lookup_table_params"]*bytes_per_param(formats.get("lookup", "INT4"))
               + geom["engram_projection_params"]*bytes_per_param("INT4"))
    engram_table_bytes = geom["engram_table_params"] * bytes_per_param("INT4") if engram else 0
    if sd_engram:
        payload -= engram_table_bytes
        sd_bytes = max(sd_bytes, math.ceil(engram_table_bytes))
    sdram_components = {
        "resident_weights": int(math.ceil(geom["resident_dense_params"] * bytes_per_param(resident_fmt))),
        "streamed_ffn_banks": int(math.ceil(geom["streamed_dense_params"] * bytes_per_param(formats.get("streamed", "INT4")))),
        "expert_pool": int(math.ceil(geom["expert_total_params"] * bytes_per_param(formats.get("experts", "INT4")))),
        "lookup_tables_on_sdram": int(math.ceil((geom["lookup_table_params"]
            - (geom["engram_table_params"] if sd_engram else 0)) * bytes_per_param(formats.get("lookup", "INT4")))),
        "engram_projections": int(math.ceil(geom["engram_projection_params"] * bytes_per_param("INT4"))) }
    if ext.get("sd_catalog_bytes") and sd_switch_bytes:
        # The full expert catalog lives on SD; only the configured topic bank is staged in cartridge SDRAM.
        payload -= geom["expert_total_params"] * bytes_per_param(formats.get("experts", "INT4"))
        payload += int(ext.get("active_bank_bytes", sd_switch_bytes))
    if ext.get("sd_catalog_bytes"):
        sd_bytes = max(sd_bytes, int(ext["sd_catalog_bytes"]))
        # Active topic bank remains on SDRAM. Catalog capacity is not a per-token SD read.
    sdram_total = math.ceil(payload) + SC64_RESERVE
    # Actual PI traffic for streamed cores: each distinct core group is read once/token.
    if not cfg.get("core_resident", True):
        pi_bytes += core_pi_bytes
    # Amdahl shares are fractions of the model's predicted per-token time.
    shares = {"rsp_gemv_head": rsp_gemv_head/total if total else 0.0,
              "attention_rsp": rsp_attention/total if total else 0.0,
              "cpu_stages": cpu/total if total else 0.0,
              "pi_wait": pi_wait/total if total else 0.0}
    result = {
        "id": candidate["id"], "family": candidate["family"], "model_label": LABEL, "sim_version": sim_version,
        "layout_guard": LAYOUT_GUARD if v23 else None,
        "layout_risk_ms": ({"hi_side_ms": layout_risk, "guard_record": bool(ext.get("layout_guard_pass")),
                            "note": "code-layout (I-cache alias) blind spot, MEASURED-PHYS +67 ms on 2026-10-19; hi side only"}
                           if v23 else None),
        "scenario_label": candidate.get("scenario", LABEL), "config": cfg,
        "extensions": ext, "weight_formats": formats,
        "parameters": {"resident_dense": geom["resident_dense_params"], "streamed_dense": geom["streamed_dense_params"],
                       "experts_total": geom["expert_total_params"], "lookup_tables": geom["lookup_table_params"],
                       "engram_projection": geom["engram_projection_params"], "unique_total": geom["unique_params"],
                       "active_per_token": geom["active_params_per_token"],
                       "expert_active_per_token": geom["expert_active_params"],
                       "lora_params_per_loop": geom["lora_params_per_loop"], "lora_macs_per_loop": geom["lora_macs_per_loop"]},
        "compute": {"body_macs_per_token": resident_body_macs,
                    "head_macs_per_token": head_macs,
                    "streamed_ffn_macs_per_token": stream_macs,
                    "expert_gemv_macs_per_token": expert_macs,
                    "lora_macs_per_token": lora_macs,
                    "embedding_projection_macs_per_token": embedding_projection_macs,
                    "rsp_gemv_macs_per_token": rsp_gemv_macs,
                    "attention_macs_per_token": geom["layers"]*geom["total_loops"]*2*geom["n_heads"]*context*geom["head_dim"],
                    "macs_per_token": rsp_gemv_macs
                        + geom["layers"]*geom["total_loops"]*2*geom["n_heads"]*context*geom["head_dim"],
                    "pi_bytes_per_token": pi_bytes, "stage_ms_per_token": stage_details,
                    "unattributed_baseline_ms": calibration.get("unattributed_ms", 0.0),
                    "ms_per_token": total, "lo80_ms": lo, "hi80_ms": hi, "amdahl_shares": shares,
                    "kernel_rate_scenarios_mmac_s": rate_specs,
                    "kernel_rate_interval_ms_per_token": {"low_time_at_high_rate":low_time,"high_time_at_low_rate":high_time},
                    "resource_ms": {"rsp_gemv_head": rsp_gemv_head, "attention_rsp": rsp_attention,
                                    "cpu_stages": cpu, "pi_wait": pi_wait}},
        "memory": {"rdram_highwater_bytes": int(rdram), "rdram_safety_limit_bytes": RDRAM_LIMIT,
                   "rdram_feasible": rdram <= RDRAM_LIMIT, "stream_core_bank_bytes": int(core_bank_bytes),
                   "stream_active_bank_count": 1 if not cfg.get("core_resident", True) else 0,
                   "stream_prefetch_bank_count": max(0, buffers-1) if not cfg.get("core_resident", True) else 0,
                   "stream_buffer_bank_count": buffers if not cfg.get("core_resident", True) else 0,
                   # group_depth1: whole-group banks (1 or 2). ring: per-layer slots = layers_per_group + spare;
                   # prefetch count is then slots-1 slots and double_buffer_fits means spare >= 1.
                   **({"stream_buffer_unit": "layer_slot"}
                      if not cfg.get("core_resident", True) and ext.get("core_stream_policy") == "ring" else {}),
                   "stream_double_buffer_fits": bool(double_fits) if not cfg.get("core_resident", True) else None,
                   "sc64_payload_bytes": int(math.ceil(payload)), "sc64_total_with_8mib_reserve_bytes": int(sdram_total),
                   "sc64_capacity_bytes": SC64_BYTES, "sc64_payload_budget_bytes": SC64_PAYLOAD_LIMIT,
                   "sc64_feasible": sdram_total <= SC64_BYTES, "sd_bytes": int(sd_bytes),
                   "rdram_overshoot_bytes": int(max(0, rdram - RDRAM_LIMIT)),
                   "sc64_overshoot_bytes": int(max(0, sdram_total - SC64_BYTES)),
                   "stretch_feasible": bool(rdram <= RDRAM_LIMIT * (1 + STRETCH_FRACTION)
                                            and sdram_total <= SC64_BYTES * (1 + STRETCH_FRACTION)),
                   "rdram_components": rdram_components,
                   "sc64_payload_components": sdram_components,
                   "sd_random_reads_per_token": sd_random_reads,
                   "sd_random_read_bytes_per_token": sd_random_reads*512,
                   "sd_random_read_ms_per_token": stage.get("sd_random_read", 0.0),
                   "sd_random_read_primitive_ms_per_512b": SD_RANDOM_512_MS,
                   "sd_pi_bus_occupancy_ms_per_token": sd_pi_occupancy_ms,
                   "sd_pi_bus_reads_per_token": sd_bus_reads,
                   "sd_engram_table_bytes": math.ceil(engram_table_bytes) if sd_engram else 0,
                   "sd_engram_table_evidence_label": "ANALYTIC INT4 packed bytes/parameter" if sd_engram else None,
                   "sd_engram_table_source": "codesign/tools/capacity_candidates_v1.py:bytes_per_param('INT4')" if sd_engram else None,
                   "sd_pi_bus_occupancy_evidence_label": "MEASURED-PHYS; SD/PI overlap 0%" if sd_engram else None,
                   "sd_pi_bus_occupancy_source": "docs/research_notes/2026-10-17_sd_measured_v1.md" if sd_engram else None,
                   "engram_storage": engram_storage,
                   "expert_rdram_bank_bytes": int(math.ceil(expert_bank)),
                   "sd_stage_bytes_per_switch": sd_switch_bytes, "sd_stage_ms_per_switch": sd_switch_ms,
                   "sd_timing_label": "MEASURED-PHYS bulk 22.17 MB/s; charged per topic switch" if sd_switch_bytes else None},
        "feasibility": {"rdram": rdram <= RDRAM_LIMIT, "sc64_sdram": sdram_total <= SC64_BYTES,
                        "ms_le_1000": total <= 1000.0, "ms_le_667": total <= 667.0,
                        "feasible": rdram <= RDRAM_LIMIT and sdram_total <= SC64_BYTES},
        "stream_model": stream_cost,
        "expert_stream_model": expert_stream_cost,
        "core_stream_model": core_v23["info"] if core_v23 else None,
        "trainer_support": candidate.get("trainer_support", "T64CSConfig fields represented directly"),
        "trainer_ready": bool(candidate.get("trainer_ready", not candidate.get("needs_trainer_work"))),
        "runtime_needs": candidate.get("runtime_needs", []),
        "needs_trainer_work": candidate.get("needs_trainer_work", []),
        "evidence": {"stage_model": LABEL, "int4_kernel_rate": "MEASURED-PHYS SOL5 120.662 body / 121.866 head MMAC/s",
                     "scenario_rates": "ANALYTIC-FROZEN-PREDICTION where applicable",
                     "stream_model": "MEASURED-PHYS fitted to video_stream_run3; extrapolated for new shapes",
                     "memory": "ANALYTIC from measured SOL5 high-water and stated 8 MiB SC64 reserve"},
    }
    result["engram_calibration"] = {"version": engram_calibration, "ms": engram_ms}
    if multi_group_moe:
        result["sim_gap"] = MULTI_GROUP_MOE_GAP
    return result


def add_scenario_rows(base: dict[str, Any], calibration: dict[str, Any], stream_fit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rate, lo, hi, label in ((125,100,145,"cpu_rsp_1_16"),):
        r = evaluate_candidate(base, calibration, stream_fit,
                               kernel_override={"rate_mmac_s": rate, "lo80_mmac_s": lo, "hi80_mmac_s": hi})
        r["id"] = base["id"]+"_"+label
        r["scenario_label"] = "ANALYTIC-FROZEN-PREDICTION 1/16 CPU + RSP split"
        r["compute"]["scenario_rate_mmac_s"] = {"median":rate,"lo80":lo,"hi80":hi,"cpu_gemv_mmac_s_prior":[9,13]}
        rows.append(r)
    return rows


def speculative_table(base: dict[str, Any], calibration: dict[str, Any], stream_fit: dict[str, Any]) -> list[dict[str, Any]]:
    """Batch-k verify cost per accepted token, with draft and acceptance explicit."""
    ordinary = evaluate_candidate(base, calibration, stream_fit)
    stages = {k: v["ms"] for k,v in ordinary["compute"]["stage_ms_per_token"].items()}
    body_mac = ordinary["compute"]["body_macs_per_token"]
    head_mac = ordinary["compute"]["head_macs_per_token"]
    cpu_keys = set(stages)-{"gemv","head","akey","aval"}
    attention_keys = {"akey","aval"}
    out=[]
    for draft in ("prompt_lookup", "ngram_table_lookup", "early_loop_self_draft"):
        for k, rate, rate_lo, rate_hi in ((2,160,125,205),(4,205,150,270),(8,245,165,330)):
            for acceptance in (.3,.5,.7,.9):
                verify_gemv = (body_mac+head_mac)*k/(rate*1000.0)
                cpu_and_attention = sum(stages[x] for x in cpu_keys|attention_keys)*k
                if draft == "prompt_lookup": draft_ms=0.0
                elif draft == "ngram_table_lookup": draft_ms=0.0467
                else: draft_ms=sum(v for name,v in stages.items() if name not in {"head","argmax"})/4.0
                expected = sum(acceptance**i for i in range(k))
                ms = (verify_gemv+cpu_and_attention+draft_ms)/expected
                verify_slow=(body_mac+head_mac)*k/(rate_lo*1000.0)
                verify_fast=(body_mac+head_mac)*k/(rate_hi*1000.0)
                ms_lo=(verify_fast+cpu_and_attention+draft_ms)/expected
                ms_hi=(verify_slow+cpu_and_attention+draft_ms)/expected
                out.append({"draft":draft,"k":k,"kernel_rate_mmac_s":rate,"acceptance_rate":acceptance,
                            "evidence_label":"ANALYTIC-FROZEN-PREDICTION",
                            "source":"docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md",
                            "kernel_rate_interval_mmac_s":{"lo80":rate_lo,"median":rate,"hi80":rate_hi},
                            "expected_accepted_tokens_per_verify":expected,"draft_ms":draft_ms,
                            "verify_gemv_head_ms":verify_gemv,"scaled_cpu_and_attention_ms":cpu_and_attention,
                            "ms_per_accepted_token":ms,"lo80_ms_per_accepted_token":ms_lo,
                            "hi80_ms_per_accepted_token":ms_hi,
                            "baseline_ms_per_token":ordinary["compute"]["ms_per_token"],
                            "break_even":ms < ordinary["compute"]["ms_per_token"],
                            "label":"ANALYTIC-FROZEN-PREDICTION; acceptance measured separately"})
    return out


def _mem_ok(r: dict[str, Any], stretch: bool = False) -> bool:
    m = r["memory"]
    return bool(m.get("stretch_feasible")) if stretch else bool(m["rdram_feasible"] and m["sc64_feasible"])


def pareto(rows: list[dict[str, Any]], max_ms: float, stretch: bool = False) -> list[dict[str, Any]]:
    candidates = [r for r in rows if _mem_ok(r, stretch) and r["compute"]["ms_per_token"] <= max_ms]
    frontier=[]
    for r in candidates:
        p, t = r["parameters"]["unique_total"], r["compute"]["ms_per_token"]
        dominated = any((q["parameters"]["unique_total"] >= p and q["compute"]["ms_per_token"] <= t
                         and (q["parameters"]["unique_total"] > p or q["compute"]["ms_per_token"] < t)) for q in candidates)
        if not dominated:
            frontier.append(r)
    return sorted(frontier, key=lambda x:(x["compute"]["ms_per_token"],-x["parameters"]["unique_total"]))


def pareto_int4(rows: list[dict[str, Any]], max_ms: float, stretch: bool = False) -> list[dict[str, Any]]:
    """The primary W1 frontier excludes frozen-kernel and non-INT4 scenarios."""
    eligible = []
    for row in rows:
        fmts = row.get("weight_formats", {})
        if any(fmts.get(k, "INT4") != "INT4" for k in ("resident", "streamed", "experts", "lookup")):
            continue
        label = str(row.get("scenario_label", ""))
        if "ANALYTIC-FROZEN-PREDICTION" in label:
            continue
        if any("ANALYTIC-FROZEN-PREDICTION" in str(s.get("evidence_label", ""))
               for s in row["compute"]["stage_ms_per_token"].values()):
            continue
        eligible.append(row)
    return pareto(eligible, max_ms, stretch)


# Held-out residuals of SIM v2.3 on new-geometry console plans (MEASURED-PHYS). A correction fitted on them is IN-SAMPLE:
# MoE v3 (b2c3391, Tensor64-Private/working/heldout_moe_v3/captures/score_v3.json): (meas-SIM)/meas +4.7..+6.7%; worst t2
# measured/SIM = 534.8/499.1;
# X5 v3 ring (8f2b14a): exposed core PI wait measured 51.6 ms vs SIM 91.5 ms (ring total -10.07%; depth-1 rows passed).
MOE_INSAMPLE_FACTOR = 534.8 / 499.1
RING_WAIT_INSAMPLE_FACTOR = 51.6 / 91.5
INSAMPLE_LABEL = "IN-SAMPLE correction (fitted on the held-out captures it would be scored on)"


def in_sample_correction(row: dict[str, Any]) -> dict[str, Any] | None:
    """SIM v2.3 ms/token adjusted by the held-out residual of the row's family; None where the family passed unadjusted."""
    cfg, ext, c = row["config"], row.get("extensions", {}), row["compute"]
    ms = c["ms_per_token"]
    if cfg.get("use_moe"):
        return {"ms": ms * MOE_INSAMPLE_FACTOR, "rule": f"MoE x{MOE_INSAMPLE_FACTOR:.4f} (worst MoE v3 case t2, measured/SIM 534.8/499.1)",
                "label": INSAMPLE_LABEL, "source": "b2c3391; heldout_moe_v3/captures/score_v3.json"}
    if not cfg.get("core_resident", True) and ext.get("core_stream_policy") == "ring":
        wait = float((c["stage_ms_per_token"].get("core_pi_wait") or {}).get("ms", 0.0))
        return {"ms": ms - wait * (1 - RING_WAIT_INSAMPLE_FACTOR),
                "rule": f"ring exposed core PI wait x{RING_WAIT_INSAMPLE_FACTOR:.3f} (X5 v3 51.6/91.5 ms)",
                "label": INSAMPLE_LABEL, "source": "8f2b14a; heldout_x5_pingpong_v3 captures"}
    return None


def _ffn_rdram_bytes_per_unit(row: dict[str, Any]) -> float:
    """RDRAM bytes freed per unit of shared FFN width removed (ANALYTIC; resident fmt bytes/param)."""
    cfg, m = row["config"], row["memory"]
    d = int(cfg["d_model"]); bpp = bytes_per_param(row.get("weight_formats", {}).get("resident", "INT4"))
    layers, groups = int(cfg["n_physical_layers"]), int(cfg.get("n_groups", 1))
    if cfg.get("core_resident", True):
        copies = groups * layers
    elif m.get("stream_buffer_unit") == "layer_slot":
        copies = int(m["stream_buffer_bank_count"])
    else:
        copies = int(m["stream_buffer_bank_count"]) * layers
    return copies * 3 * d * bpp


def stretch_recovery(row: dict[str, Any]) -> str:
    """Overshoot bytes over the strict limits and what would recover them (ANALYTIC levers, none measured yet)."""
    m, cfg = row["memory"], row["config"]
    levers = []
    o = int(m.get("rdram_overshoot_bytes", 0))
    if o:
        per = _ffn_rdram_bytes_per_unit(row)
        if per > 0:
            df = int(math.ceil(o / per / 64.0) * 64)
            levers.append(f"detune shared FFN -{df} ({cfg['shared_ffn_hidden']}->{cfg['shared_ffn_hidden'] - df})")
        if (not cfg.get("core_resident", True) and m.get("stream_buffer_unit") == "layer_slot"
                and int(cfg["n_physical_layers"]) > 2):
            levers.append("regroup to 2 layers/group (3-slot ring, X5 v3 geometry)")
        levers.append("code/data placement + cache audit (workstream ab789dd, savings unmeasured)")
        levers.append("RDRAM 9th bit (research 8d42086, pending)")
    s = int(m.get("sc64_overshoot_bytes", 0))
    if s:
        levers.append("shrink the 8 MiB SC64 reserve or move tables to SD")
    parts = []
    if o:
        parts.append(f"RDRAM +{o:,} B (+{100.0 * o / RDRAM_LIMIT:.1f}%)")
    if s:
        parts.append(f"SC64 +{s:,} B (+{100.0 * s / SC64_BYTES:.1f}%)")
    return ("; ".join(parts) or "none") + (" — " + "; ".join(levers) if levers else "")


def _fmt_m(n: float) -> str:
    return f"{n/1e6:.2f}M"


def write_candidate_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines=["# Capacity candidate output rows", "",
           f"Evidence model: {LABEL}. Stage evidence labels: SIM-SOL5 = {LABEL}; SIM-EXTRAP and ANALYTIC-FROZEN-PREDICTION are spelled out where used. The JSON includes each stage source path, interval, and full label.",
           "", "| ID | Unique params by class (resident / streamed / experts / lookup / Engram projections) | Active params/token | RSP GEMV MACs | Attention MACs | PI B/token | SC64 payload B | SD B | RDRAM high-water B | Core bank B | Active / prefetch banks | Double-buffer fits | ms/token [80%] | Per-stage ms | Per-stage evidence and source | Flags | Feasible |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
    for r in rows:
        p=r["parameters"]; c=r["compute"]; m=r["memory"]
        classes=" / ".join(_fmt_m(p[k]) for k in ("resident_dense","streamed_dense","experts_total","lookup_tables","engram_projection"))
        flags=r.get("scenario_label",LABEL)
        if r.get("needs_trainer_work"):
            flags += "; needs-trainer-work"
        feas="RDRAM+SC64" if r["feasibility"]["feasible"] else "; ".join(k for k,v in r["feasibility"].items() if k in ("rdram","sc64_sdram") and not v)+" infeasible"
        terms=c["stage_ms_per_token"]
        stage_ms="; ".join(f"{k}={v['ms']:.2f}" for k,v in terms.items())
        stage_labels="; ".join(f"{k}={v.get('evidence_label')} ({v.get('source')})" for k,v in terms.items())
        bank_count=f"{m['stream_active_bank_count']} / {m['stream_prefetch_bank_count']}"
        double_fit="n/a" if m["stream_double_buffer_fits"] is None else str(m["stream_double_buffer_fits"])
        lines.append(f"| {r['id']} | {classes} | {_fmt_m(p['active_per_token'])} | {c['rsp_gemv_macs_per_token']:,} | {c['attention_macs_per_token']:,} | {c['pi_bytes_per_token']:,} | {m['sc64_payload_bytes']:,} | {m['sd_bytes']:,} | {m['rdram_highwater_bytes']:,} | {m['stream_core_bank_bytes']:,} | {bank_count} | {double_fit} | {c['ms_per_token']:.2f} [{c['lo80_ms']:.2f}, {c['hi80_ms']:.2f}] | {stage_ms} | {stage_labels} | {flags} | {feas} |")
    path.write_text("\n".join(lines)+"\n")


def write_report(path: Path, rows: list[dict[str, Any]], calibration: dict[str, Any], stream_fit: dict[str, Any],
                 scenarios: list[dict[str, Any]], speculative: list[dict[str, Any]]) -> None:
    byid={r["id"]:r for r in rows}
    p1=pareto(rows,1000); p2=pareto(rows,667)
    # Select ten review points: anchors, best feasible density, MoE/stream/lookup/LoRA exemplars.
    picks=[]
    for key in ("R0","R0_engram_1x","R0_engram_1p5x","R1_ffn2048","R1_ffn2048_dense_only","R2_loops6"):
        if key in byid: picks.append(byid[key])
    for family in ("streamed_ffn","streamed_moe","per_loop_lora","sd_staged_bank"):
        eligible=[r for r in rows if r["family"]==family and r["feasibility"]["feasible"]
                  and r["compute"]["ms_per_token"]<=1000]
        if eligible:
            picks.append(max(eligible,key=lambda r:r["parameters"]["unique_total"]))
    unique=[]
    seen=set()
    for r in picks:
        if r["id"] not in seen: unique.append(r); seen.add(r["id"])
    picks=unique[:10]
    dense_payload = candidate_geometry(make_candidate("budget_base", "x", _config()))["resident_dense_params"] * bytes_per_param("INT4")
    engram_1 = sum(_engram_spec(1.0)["rows"]) * _engram_spec(1.0)["heads"] * _engram_spec(1.0)["d_head"] * bytes_per_param("INT4")
    engram_15 = sum(_engram_spec(1.5)["rows"]) * _engram_spec(1.5)["heads"] * _engram_spec(1.5)["d_head"] * bytes_per_param("INT4")
    engram_projection_bytes = candidate_geometry(make_candidate("budget_engram", "x", _config(engram_v2=_engram_spec())))["engram_projection_params"] * bytes_per_param("INT4")
    expert_bank_bytes = 3 * 3 * D0 * 512 * bytes_per_param("INT4")
    def residual_experts(engram_bytes: float) -> tuple[float, float]:
        remaining = SC64_PAYLOAD_LIMIT - dense_payload - engram_bytes - engram_projection_bytes
        return remaining, remaining/expert_bank_bytes
    lines=["# Capacity candidates: SOL5-calibrated simulator screen",
           "", f"**Evidence label:** {LABEL}. All latency points are simulator predictions or explicitly labeled frozen scenarios; no candidate architecture has a physical end-to-end result.",
           "", "## Part 1 — MoE line history", "",
           "| Run | Total / active params | Tokens | Results vs matched dense | Decision |",
           "|---|---:|---:|---|---|",
           "| A2 shared-KV dense | 15.477M / 15.477M | 98.304M | FineWeb NLL 4.1539; Pan Docs 4.446042 | Matched 12k control. |",
           "| M3 route-tied top-2 MoE | 91.040M / ~20.261M (derived) | 98.304M | FineWeb 3.7310 (-0.4229); Pan Docs 4.213611 (-0.232431); expert-drop 0.0058; MC600 absent | Best small matched-token series result, not size/compute matched; no park/promote decision found. |",
           "| MoE32 INT4-QAT | E128 34.417M; E256 59.583M | none | Four canaries prepared; no CUDA training or quality receipt | Not a trained/parked model; admission gates remained unmet. |",
           "| L120 / L130 | 35.695M / 35.694M; active unscored | 1.000079B each | 48x128 generation receipts, no scored validation NLL or MC result found | No park/promote decision found. |",
           "", "Sources: `docs/research_notes/2026-10-12_ultra_g3_physical_rsp_and_mature_moe_checkpoint.md`, `2026-10-12_mac_mature_A2_E1_M3_verified_sha256_v1.json`, `2026-10-12_pandocs_M3_12k_external_holdout_v1.json`, `2026-10-13_moe32_qat_cuda_and_native_decoder_admission_checkpoint.md`, and WRX80 L120/L130 generation receipts noted in the recovered baseline gate. These facts are copied from the recovered task artifact; no WRX80 jobs were touched.",
           "", "## Part 2 — calibration and R0 gate", "",
           f"The resident stage coefficients were re-fit on accepted SOL5 `video_cached_wait_run2` (`{calibration['sources']['sol5_strict_sha256']}`) using its five decode/prefill rows. The model's measured feature point is d=512, 8 query heads, 2 KV heads, 3 physical layers, 4 loops, FFN=1024, context=128, full 8192x512 head. The new table is separate from the pre-SOL5 table; the old calibration was not edited.",
           "", f"Measured SOL5 stage rows sum to {calibration['stage_sum_ms']:.3f} ms; the recalibrated coefficient model predicts {calibration['in_sample_reproduction']['stage_predicted_ms']:.3f} ms. Adding the measured {calibration['unattributed_ms']:.3f} ms residual gives {calibration['in_sample_reproduction']['predicted_total_ms']:.3f} ms versus {calibration['in_sample_reproduction']['measured_ms']:.3f} ms MEASURED-PHYS ({calibration['in_sample_reproduction']['residual_pct']:+.3f}%). Gate: **{'PASS' if calibration['in_sample_reproduction']['within_1pct'] else 'FAIL'}** at 1%.",
           f"R0 plus the separate L110 Engram E2E proxy is {calibration['in_sample_reproduction']['predicted_total_ms']+ENGRAM_E2E_MS:.3f} ms. This is an ANALYTIC proxy, not a physical L255 run. Its 528 B row fetch and 8.070 ms E2E came from `docs/research_notes/2026-10-15_engram_e2e_integration_v1.md` / `2026-10-16_engram_capacity_recommendation_v1.md`.",
           "", f"Cross-build check: no-head R0 is {calibration['cross_build_consistency']['sol5_no_head_ms']:.3f} ms; adding the documented {calibration['cross_build_consistency']['older_build_act_adjustment_ms']:.3f} ms cached-ACT build difference from `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` predicts {calibration['cross_build_consistency']['predicted_adjusted_ms']:.3f} ms versus `video_stream_run3`'s {calibration['cross_build_consistency']['measured_ms']:.3f} ms resident control. Residual {calibration['cross_build_consistency']['residual_ms']:+.3f} ms ({calibration['cross_build_consistency']['residual_pct']:+.3f}%). This cross-build residual is reported and does not stop W1.",
           "", "The stream primitive uses physical stage rows for norm, quant, GEMV, epilogue and act, with shape counts; it separately fits CPU row/element work missing from those five stage counters, PI PWD=5 transfer time/setup, residual wait from transfer-window overrun, and resident-stage slowdown during PI. The legacy `recalibrated_simulator_v2.py` output remains frozen and is explicitly deprecated for candidate ranking: its 4.194M comment is wrong (the expression is 6.291M MAC), and its ~55.96 ms case-2 estimate misses the 115.894 ms measured added cost by ~2.07x. The new stream model does not rewrite that historical result.",
           "", "### Stream leave-one-out", "", "| Held-out case | Measured added ms | Predicted ms | Residual |", "|---:|---:|---:|---:|"]
    for c in stream_fit["leave_one_out"]:
        lines.append(f"| {c['held_out_case']} | {c['measured_added_ms']:.3f} | {c['predicted_added_ms']:.3f} | {c['residual_pct']:+.2f}% |")
    lines += ["", "The five named stage counters are measured physical values; fitted slopes are based on only three sizes (2 distinct shapes, with the largest case two copies of the 4096-wide FFN). New widths, layer placements, expert routing, CPU/RSP split, INT8/INT2, and batch-k are `SIM-EXTRAP` or analytic frozen scenarios. The hold-out residuals are internal leave-one-size-out checks on the same physical capture, not independent held-out validation.",
              "", "## Part 3 — candidate set and Pareto", "",
              "The JSON candidate `config` uses the requested `T64CSConfig` fields directly: d_model, n_heads, n_kv_heads, n_physical_layers, loops, loops_per_group, shared_ffn_hidden, use_moe, num_experts, expert_ffn_hidden, top_k, route_mode, moe_route_source, core_resident, n_groups, engram_v2 and head_rank. The stage model keeps K/V projection counts once per physical layer, as in the SOL5 calibration; this is an explicit schedule assumption, not a claim about another loop-sharing configuration.",
              "", "Anchor mapping: R0 is the SOL5 resident feature shape without an Engram E2E stage; R0_engram_1p5x matches L255's 1.5x rows from `experiments/t64_quality/queue_long_v2_append_wave27_l255_wsd.json`; R1 and R2 carry that same table to match L257 and L258. The older ledger's L257 615 ms / +0.32 MiB estimate (`docs/research_notes/ULTRA_DECISION_LEDGER.md:148`) used a factorized-head assumption, while the L257 training config (`experiments/t64_quality/queue_long_v2_append_wave32_l257_ffn2048.json`) has no `head_rank`; this report uses the full tied head. The refreshed R1 time and RDRAM screen therefore are not a direct replacement for the older configuration's number.",
              "", "INT4/INT8/INT2 storage uses the W1 task convention of packed codes plus 2 B per 64 weights. The trainer's present fake-INT4 tile exporter instead records one FP16 scale per 8x64 tile; these are different byte contracts, so storage bytes below are planning estimates and require an exporter binding before ROM build.",
              "MoE routing separates router GEMV from CPU top-k. Router GEMV uses the MEASURED-PHYS scalar C CPU GEMV rate of 4.3 MMAC/s (ROM 2 v4, INT8); top-k is approximated as `n_experts × top_k` comparisons per routing call at an 11 Mop/s ANALYTIC-SCENARIO rate.",
              "", "Streamed core family uses `core_resident=false`, `n_groups>1`: each distinct group is read once/token and looped in RDRAM. The memory rows count one active group plus zero or one prefetch group. Double buffering is true only when the two-bank high-water fits 7,597,480 B; a one-bank schedule can still fit and is reported separately.",
              "", "### Engram versus expert capacity at the fixed 56 MiB payload budget", "",
              "The comparison includes the baseline resident dense model payload and Engram projections, and applies the W1 INT4 byte convention. One 512-wide expert bank here means one expert in each of the three physical layers.",
              "", "| Engram table | Table bytes | Projection bytes | Dense core/head bytes | Remaining for experts | 512-wide one-expert/layer banks |",
              "|---|---:|---:|---:|---:|---:|"]
    for label,ebytes in (("none",0.0),("1x",engram_1),("1.5x",engram_15)):
        rem, banks=residual_experts(ebytes)
        proj=engram_projection_bytes if ebytes else 0
        lines.append(f"| {label} | {ebytes:,.0f} | {proj:,.0f} | {dense_payload:,.0f} | {rem:,.0f} | {banks:.1f} |")
    lines += [
              "", "### Pareto at ≤1,000 ms/token", "", "| Candidate | Unique params | Active params/token | ms/token | Binding resource | Scenario flags |",
              "|---|---:|---:|---:|---|---|"]
    for r in p1:
        flags=r.get("scenario_label",LABEL)
        if r.get("needs_trainer_work"): flags += "; needs-trainer-work"
        lines.append(f"| {r['id']} | {_fmt_m(r['parameters']['unique_total'])} | {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} [{r['compute']['lo80_ms']:.1f}, {r['compute']['hi80_ms']:.1f}] | {binding_resource(r)} | {flags} |")
    lines += ["", "### Pareto at ≤667 ms/token", "", "| Candidate | Unique params | Active params/token | ms/token | Binding resource | Scenario flags |", "|---|---:|---:|---:|---|---|"]
    for r in p2:
        flags=r.get("scenario_label",LABEL)
        if r.get("needs_trainer_work"): flags += "; needs-trainer-work"
        lines.append(f"| {r['id']} | {_fmt_m(r['parameters']['unique_total'])} | {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} [{r['compute']['lo80_ms']:.1f}, {r['compute']['hi80_ms']:.1f}] | {binding_resource(r)} | {flags} |")
    lines += ["", "Frontiers are Pareto filters over unique stored parameters (maximize) and median ms/token (minimize), after RDRAM/SC64 feasibility. Active params/token is shown as a separate column; it is not an optimization objective. Multiple equal-point rows can remain when geometry/scenario provenance differs. Full per-candidate Markdown rows, including resource terms and flags, are in `codesign/results/capacity-candidates-v1/candidate_rows.md`.",
              "", "### Amdahl shares for R0 and frontier points", "",
              "| Candidate | RSP GEMV + head | Attention RSP | CPU stages | PI wait | Binding |", "|---|---:|---:|---:|---:|---|"]
    amdahl={"R0":byid["R0"]}
    for r in p1+p2: amdahl[r["id"]]=r
    cpu_limited=[]
    for r in amdahl.values():
        s=r["compute"]["amdahl_shares"]
        if s["cpu_stages"]>=s["rsp_gemv_head"]: cpu_limited.append(r["id"])
        lines.append(f"| {r['id']} | {100*s['rsp_gemv_head']:.1f}% | {100*s['attention_rsp']:.1f}% | {100*s['cpu_stages']:.1f}% | {100*s['pi_wait']:.1f}% | {binding_resource(r)} |")
    if cpu_limited:
        lines.append("")
        lines.append("CPU stages are at least as large as the RSP GEMV+head slice for: " + ", ".join(cpu_limited) + ". On those points, CPU-stage work should be tested before additional GEMV-only tuning.")
    else:
        lines.append("")
        r0_int2=byid.get("dense_d512_l3_f1024_x4_int2")
        if r0_int2:
            lines.append("CPU stages do not exceed RSP GEMV+head on these single-token frontiers. In the same R0 geometry with the frozen INT2 rate, the CPU share is {:.1f}% versus {:.1f}% RSP GEMV+head.".format(
                100*r0_int2["compute"]["amdahl_shares"]["cpu_stages"],
                100*r0_int2["compute"]["amdahl_shares"]["rsp_gemv_head"]))
            r0_stages={k:v["ms"] for k,v in byid["R0"]["compute"]["stage_ms_per_token"].items()}
            cpu_only=sum(v for k,v in r0_stages.items() if k not in {"gemv","head","akey","aval"})
            k4=next(x for x in speculative if x["draft"]=="prompt_lookup" and x["k"]==4 and x["acceptance_rate"]==.9)
            k8=next(x for x in speculative if x["draft"]=="prompt_lookup" and x["k"]==8 and x["acceptance_rate"]==.9)
            lines.append("After batch-k GEMV acceleration, CPU stages are the bottleneck for larger verification batches: CPU-only work is {:.1f} ms at k=4 and {:.1f} ms at k=8, versus GEMV+head verify {:.1f} / {:.1f} ms. These verify costs scale with k before division by accepted tokens, so CPU-stage work must be included when evaluating k≥4.".format(
                cpu_only*4, cpu_only*8, k4["verify_gemv_head_ms"], k8["verify_gemv_head_ms"]))
        else:
            lines.append("CPU stages do not exceed RSP GEMV+head on these single-token frontiers; speculative batch-k still scales CPU work with k, so CPU-stage work must remain in those comparisons.")
    lines += ["", "### Frozen kernel-rate inputs", "", "| Kernel scenario | Median MMAC/s | Frozen 80% interval | Evidence |", "|---|---:|---:|---|"]
    for key,title in (("INT4","current INT4"),("INT4_ROW_SCALE","per-row-scale INT4"),("INT8","INT8"),("INT2","signed INT2")):
        x=KERNEL_RATES[key]
        lines.append(f"| {title} | {x['median']:.0f} | [{x['lo80']:.0f}, {x['hi80']:.0f}] | {x['label']} |")
    lines += [
              "", "### Review points", "", "| Candidate | Unique / active params | ms/token | RDRAM / SC64 payload | Why it is useful |", "|---|---:|---:|---:|---|"]
    reasons={"R0":"SOL5 in-sample anchor; Engram-free physical decoder shape.",
             "R0_engram_1x":"Base L255-scale table proxy; tests the memory/time premium.",
             "R0_engram_1p5x":"1.5x rows matches the current knowledge-table scale.",
             "R1_ffn2048":"Exact L257 width and 1.5x Engram config; current full-head RDRAM estimate exceeds the safety ceiling.",
             "R1_ffn2048_dense_only":"Separates FFN-width cost from the 1.5x Engram table.",
             "R2_loops6":"L258 loop-depth anchor with L255's 1.5x Engram table.",
             "stream_f2048_per_layer_int4":"Measures the value of one unshared FFN bank per physical layer.",
             "moe_e128_f512_k1_prev_token_held":"Largest expert pool in the grid with one expert/layer and loop reuse.",
             "shared_core_loop_lora_r8":"Adds recurrence specialization; needs trainer implementation.",
             "sd_topic_bank_512mb_catalog":"Shows SD as a topic-switch bulk store; no random SD reads are charged per token."}
    for r in picks:
        family_why={"streamed_ffn":"Compares one-use versus reused FFN banks under measured PI/overlap primitives.",
                    "streamed_moe":"Separates expert-pool capacity, top-k active work, route lead, and expert INT2 scenario.",
                    "per_loop_lora":"Measures per-loop specialization capacity and work; needs trainer support.",
                    "sd_staged_bank":"Shows SD as topic-switch bulk storage; no random SD reads are charged per token."}
        why=reasons.get(r["id"],family_why.get(r["family"],"Architecture-family comparison; see JSON for assumptions and flags."))
        lines.append(f"| {r['id']} | {_fmt_m(r['parameters']['unique_total'])} / {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} | {r['memory']['rdram_highwater_bytes']:,} / {r['memory']['sc64_payload_bytes']:,} B | {why} |")
    lines += ["", "### Analytic kernel scenarios", "", "Frozen rate rows from `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` replace the old generic 0.5x/1.0x/1.5x knobs: current INT4 121 MMAC/s; row-scale INT4 150 [115,185]; INT8 65; signed INT2 145 [80,230]; batch-k INT4 k=2/4/8 at 160/205/245 MMAC/s. Only current INT4 is MEASURED-PHYS. CPU GEMV is an ANALYTIC frozen prior of 9–13 MMAC/s; the 1/16 CPU/RSP row uses the source's 125 [100,145] MMAC/s total split estimate.",
              "", f"The baseline Amdahl partition is RSP GEMV+head {100*byid['R0']['compute']['amdahl_shares']['rsp_gemv_head']:.1f}%, attention RSP {100*byid['R0']['compute']['amdahl_shares']['attention_rsp']:.1f}%, CPU stages {100*byid['R0']['compute']['amdahl_shares']['cpu_stages']:.1f}%, PI wait {100*byid['R0']['compute']['amdahl_shares']['pi_wait']:.1f}%. After a kernel-rate scenario raises GEMV throughput, the remaining norm/quant/epilogue/activation/softmax CPU stages stay large; if CPU stages exceed the GEMV+head slice at a candidate point, CPU-stage work becomes the next target.",
              "", "Batch-k is only a speculative/multi-token verification scenario. Each row pays draft cost + one k-column verify pass, scales per-token CPU/attention stages and the head by k without amortization, and divides by `1 + p + … + p^(k−1)` expected accepted tokens. No acceptance rate is asserted. Prompt lookup cost is zero only as an optimistic upper bound; n-gram lookup uses the measured coalesced PI-row latency proxy; early-loop self-draft costs one quarter of the base body GEMV at the default four-loop anchor.",
              "", "| Draft | k | p=.3 | p=.5 | p=.7 | p=.9 |", "|---|---:|---:|---:|---:|---:|"]
    for draft in ("prompt_lookup","ngram_table_lookup","early_loop_self_draft"):
        for k in (2,4,8):
            vals=[next(x for x in speculative if x["draft"]==draft and x["k"]==k and x["acceptance_rate"]==p) for p in (.3,.5,.7,.9)]
            lines.append(f"| {draft} | {k} | " + " | ".join(f"{v['ms_per_accepted_token']:.1f}{'*' if v['break_even'] else ''} [{v['lo80_ms_per_accepted_token']:.1f}, {v['hi80_ms_per_accepted_token']:.1f}]" for v in vals) + " |")
    lines += ["", "A trailing asterisk marks a speculative point below the single-token R0 estimate at that acceptance rate."]
    lines += ["", "### Unmodeled trainer work and limits", "",
              "Per-layer embeddings (8K × 128/256/512 × layers), INT2 QAT/runtime, per-loop LoRA deltas (ranks 2/4/8 on q/o/gate/up/down), external streamed-FFN runtime, token-hash routing and SD topic-bank staging are marked `needs-trainer-work` in the candidate JSON. LoRA entries report unique parameters and MACs per loop. The SD row stores a 512 MB catalog on card and stages a 16 MiB topic bank to SDRAM at 22.17 MB/s (about {:.1f} ms/switch); it charges no per-token random reads. Custom inputs can specify `sd_random_reads_per_token`, priced at the MEASURED-PHYS 0.889 ms p50 per 512 B from `2026-10-19_sd_tail_probe_physical_results_v1.md` (201,600 reads).".format(16*1024*1024/SD_BULK_B_PER_MS),
              "", "No candidate is selected here. The result is a resource/latency screen for W2 probe selection, not a quality estimate or training recommendation."]
    path.write_text("\n".join(lines)+"\n")


def trainer_expressibility_smoke() -> dict[str, Any]:
    """Run a tiny CPU forward for the trainer field combinations used by A-D."""
    import torch
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

    engram = {"orders": [2, 3], "heads": 2, "d_head": 4,
              "rows": [17, 19], "table_bits": 4, "seed": 0}
    base = dict(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=1, head_dim=4,
                max_seq_len=8, n_physical_layers=1, loops=2, shared_ffn_hidden=16,
                num_experts=2, expert_ffn_hidden=8, top_k=1, use_engram=False,
                engram_v2=engram)
    cases = {
        "A": {**base, "use_moe": False},
        "B": {**base, "use_moe": False, "shared_ffn_hidden": 24},
        "C": {**base, "use_moe": True, "route_mode": "per_layer", "moe_route_source": "prev_token",
              "moe_prev_passes": 2},
        "D": {**base, "use_moe": False, "core_resident": False, "n_groups": 2,
              "loops_per_group": (2, 2)},
    }
    out: dict[str, Any] = {}
    for family, kwargs in cases.items():
        try:
            cfg = T64CSConfig(**kwargs)
            model = T64CSHybrid(cfg).cpu().eval()
            with torch.inference_mode():
                logits, aux = model(torch.tensor([[1, 2, 3]], dtype=torch.long))
            out[family] = {"pass": bool(logits.shape == (1, 3, 32) and torch.isfinite(logits).all()),
                           "logits_shape": list(logits.shape), "aux_finite": bool(torch.isfinite(aux).all()),
                           "source": "experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid"}
        except Exception as exc:
            out[family] = {"pass": False, "error": f"{type(exc).__name__}: {exc}",
                           "source": "experiments/t64_quality/t64cs_hybrid.py:T64CSConfig/T64CSHybrid"}
    out["D_streamed_per_pass_ffn_extension"] = {
        "pass": False, "reason": "per-pass streamed FFN banks are candidate extensions, not T64CSConfig fields",
        "source": "codesign/tools/capacity_candidates_v1.py:extensions.streamed_ffn"}
    return out


def _int4_row(row: dict[str, Any]) -> bool:
    fmts = row.get("weight_formats", {})
    return (all(fmts.get(k, "INT4") == "INT4" for k in ("resident", "streamed", "experts", "lookup"))
            and "ANALYTIC-FROZEN-PREDICTION" not in str(row.get("scenario_label", "")))


def _best_family_row(rows: list[dict[str, Any]], family: str, budget: float,
                     stretch: bool = False) -> dict[str, Any] | None:
    eligible = [r for r in rows if r["family"] == family and _int4_row(r)
                and _mem_ok(r, stretch) and r["compute"]["ms_per_token"] <= budget]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["parameters"]["unique_total"], -r["compute"]["ms_per_token"]))


def _capacity_row(r: dict[str, Any], budget: str) -> str:
    if r is None:
        return f"| {budget} | — | no feasible INT4 row | — | — | — | — | — | — | — | — | — |"
    c, m, p = r["compute"], r["memory"], r["parameters"]
    evidence = "SIM/SIM-EXTRAP; codesign/results/e2e-stage-primitives-sol5-v1/calibration.json; "
    if r.get("expert_stream_model"):
        evidence += "stream-fit.json; "
    if m.get("engram_storage") == "sd":
        evidence += "MEASURED-PHYS; docs/research_notes/2026-10-17_sd_measured_v1.md; "
    evidence += ("SIM v2.3 held-out checked per family on console probe plans (ledger 166f4ec / 8f2b14a / b2c3391), "
                 "not on this exact row" if r.get("sim_version") == "v2.3" else "no held-out end-to-end candidate result")
    return (f"| {budget} | {r['id']} | {c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, {c['hi80_ms']:.1f}] | "
            f"{m['rdram_highwater_bytes']:,} | {m['sc64_payload_bytes']:,} | {m['sd_bytes']:,} | "
            f"{c['pi_bytes_per_token']:,} | {binding_resource(r)} | {_fmt_m(p['unique_total'])} | "
            f"{_fmt_m(p['active_per_token'])} | {'yes' if r.get('trainer_ready') else 'no'} | {evidence} |")


def _is_variant(row: dict[str, Any]) -> bool:
    return row["id"].endswith(("_ring_cr", "_cr")) and row["family"] in {"family_C_moe_engram", "family_D_streamed_core"}


def _delta_table_v3(rows: list[dict[str, Any]], prior_path: Path | None) -> list[str]:
    """Per-family v2.1 -> v3 ms/token change over ids present in both runs."""
    prior_path = prior_path or ROOT / "codesign/results/capacity-candidates-v2/predictions.json"
    out = ["## Per-family latency delta v2.1 -> v3", "",
           f"Shared candidate ids only (the new `_ring_cr` / `_cr` variants have no v2.1 counterpart). v2.1 source: `{prior_path.relative_to(ROOT) if prior_path.is_relative_to(ROOT) else prior_path}`.", "",
           "| Family | Shared ids | v2.1 median ms | v3 median ms | Delta min ms | Delta median ms | Delta max ms |", "|---|---:|---:|---:|---:|---:|---:|"]
    if not prior_path.exists():
        return out + ["| — | 0 | — | — | — | — | — |", ""]
    old_by = {r["id"]: r for r in json.loads(prior_path.read_text())["results"]}
    fam: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        o = old_by.get(r["id"])
        if o is not None:
            fam.setdefault(r["family"], []).append((o["compute"]["ms_per_token"], r["compute"]["ms_per_token"]))
    for family in sorted(fam):
        pairs = fam[family]
        d = [n - o for o, n in pairs]
        out.append(f"| {family} | {len(pairs)} | {statistics.median(o for o, _ in pairs):.1f} | "
                   f"{statistics.median(n for _, n in pairs):.1f} | {min(d):+.1f} | {statistics.median(d):+.1f} | {max(d):+.1f} |")
    return out + [""]


V3_CHANGELOG = [
    "## Change log v2.1 -> v3", "",
    "The simulator is SIM v2.3 (`494c7c1`) instead of v2.1. Streamed-core rows use the discrete-event core schedule (one DMA in flight, per-slot hazards, `group_depth1` or `ring` policy) plus the cache-maintenance terms (`hitops_x5path` or `cpu_read_ranges`, MEASURED-PHYS X5 v3: depth-1 + hit-ops 869.7 ms, depth-1 + `cpu_read_ranges` 797.3 ms, ring with 1 spare + `cpu_read_ranges` 492.3 ms) and the streamed-stage slowdown. MoE rows use slot-resident expert counts (SOL5 count model, no stream-fit CPU term) and the v2.3 fence event model; `prev_token` held experts refill the same per-layer slot, so only one live expert bank is counted.", "",
    "New variants, emitted next to (never replacing) the originals: every family D row also exists as `<id>_ring_cr` (`core_stream_policy=ring`, `core_spare_slots=1`, `cache_maintenance=cpu_read_ranges`, `cpu_read_range_bytes=8192`); every family C `prev_token` row also exists as `<id>_cr` (`cache_maintenance=cpu_read_ranges`, `cpu_read_range_bytes=0` because the CPU never reads expert slots). The `_cr` MoE path is still being validated on the console, so those rows are SIM-EXTRAP until the report that admits them.", "",
    "Family D geometry added: `[2,2,2]` and `[3,3,3]` loops over 3 groups x 2 layers/group (`n_physical_layers=2`), the MEASURED-PHYS X5 v3 layout. Same 6 physical layers as the 2 x 3 rows, but a ring needs only 3 layer slots (2 + 1 spare) instead of 4, so the ring fits the strict RDRAM limit.", "",
    "Memory-stretch tier (owner 2026-10-19 23:5x): rows record `rdram_overshoot_bytes`, `sc64_overshoot_bytes` and `stretch_feasible` (+10% over each limit); a separate stretch frontier and stretch family winners list overshoot and recovery levers. In-sample held-out corrections (MoE x1.0715, ring exposed wait x0.564) are reported beside SIM v2.3, never in place of it.", "",
    "Ring RDRAM accounting: a `ring` streamed core allocates `layers_per_group + core_spare_slots` per-layer slots (`layer_bytes = core_bank_bytes / layers_per_group`) plus the head, instead of one or two whole groups. `stream_buffer_bank_count` is then a slot count (`stream_buffer_unit=layer_slot`) and `stream_double_buffer_fits` means at least one spare slot. `group_depth1` and legacy rows are unchanged.", ""]


def _write_report_v2(path: Path, rows: list[dict[str, Any]], calibration: dict[str, Any],
                      stream_fit: dict[str, Any], trainer_checks: dict[str, Any],
                      title: str = "Capacity candidates Pareto v2 (W1 capacity screen v2.1)",
                      v3: bool = False, prior_predictions: Path | None = None) -> None:
    byid = {r["id"]: r for r in rows}
    p1000, p667 = pareto_int4(rows, 1000), pareto_int4(rows, 667)
    named = [("R0", "R0"), ("R0_engram_1p5x", "R0_engram_1p5x (L255 recipe)"),
             ("R1_ffn2048", "L257 as trained (R1_ffn2048)"), ("R2_loops6", "R2_loops6 (L258)")]
    def named_line(ident: str, title: str) -> str:
        r = byid[ident]
        c, m, p = r["compute"], r["memory"], r["parameters"]
        return (f"| {title} | {c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, {c['hi80_ms']:.1f}] | "
                f"{m['rdram_highwater_bytes']:,} | {m['sc64_payload_bytes']:,} | {m['sd_bytes']:,} | "
                f"{c['pi_bytes_per_token']:,} | {binding_resource(r)} | {_fmt_m(p['unique_total'])} | "
                f"{_fmt_m(p['active_per_token'])} | {'yes' if r.get('trainer_ready') else 'no'} | "
                f"SIM; calibration.json; stage sources in predictions.json |")
    lines = [
        f"# {title}", "",
        "**Scope and evidence.** This is a SOL5-calibrated simulator screen. It is not a physical end-to-end result for any candidate architecture. Physical inputs are labeled `MEASURED-PHYS`; model-derived costs are `SIM` or `SIM-EXTRAP`; deliberately simplified scenarios are `ANALYTIC`. Raw input locators and digests are in the `predictions.json` calibration and stream-fit snapshots.", "",
        ] + (V3_CHANGELOG + _delta_table_v3(rows, prior_predictions) if v3 else [
        "## Change log vs v1", "",
        "MoE expert FFNs now use the fitted streamed-FFN stage counts, CPU row/element overhead, PI service, and resident slowdown instead of pure-MAC-only cost; INT2/INT8 scale only the expert GEMV component. `_stream_counts` now uses candidate `d_model`. Held prefetched experts count a current and next-token expert bank in RDRAM; `at_layer/current` count one held bank and refetch rows count two active-expert banks. LoRA and per-layer embedding projections remain pure-MAC lower bounds. The fitted transfer setup is negative (" + f"{stream_fit['per_transfer_setup_ms_fit']:.3f} ms) and is clamped to 0 ms for prediction; the raw fit is retained in the snapshot. SD Engram candidates use the card table capacity, omit Engram's 528 B SDRAM row traffic, add the H=8 read profile plus the existing 8.070 ms Engram compute proxy, and account for measured zero-overlap SD/PI serialization.", "",
        "SD evidence: `docs/research_notes/2026-10-17_sd_measured_v1.md`, §§2–4. The physical 64 KiB PI+512 B SD test measured 4.467 ms DMA alone and 5.290 ms for both sequential and concurrent issue; family A-D SD reads therefore add 0.82 ms per 512 B SD operation to PI-bus occupancy, in addition to their listed token-path lookup cost. The H=8 unbatched lookup profile adds 7.58 ms/token and the clustered scenario adds 0.98 ms/token. These measured profiles are schedule inputs; SD Engram runtime integration remains unmeasured.", "",
        "## MoE v1 → v2.1 latency change on the old frontier", "",
        "These are every MoE candidate ID that appeared on either v1 budget frontier. v1 predictions charged expert work as pure GEMV; v2.1 applies fitted streamed-FFN costs. The v1 JSON is preserved at `codesign/results/capacity-candidates-v1/predictions.json`.", "",
        "| Candidate | v1 ms/token | v2.1 ms/token [80%] | Delta ms | v2.1 RDRAM B | Evidence |", "|---|---:|---:|---:|---:|---|"])
    old_path = ROOT / "codesign/results/capacity-candidates-v1/predictions.json"
    if not v3 and old_path.exists():
        old = json.loads(old_path.read_text())
        old_by = {r["id"]: r for r in old["results"]}
        old_ids = set()
        for key in ("pareto_1000_ids", "pareto_667_ids"):
            old_ids.update(i for i in old.get(key, []) if i in old_by and old_by[i]["family"] == "streamed_moe")
        for ident in sorted(old_ids):
            cur = byid.get(ident)
            if cur is None:
                continue
            old_ms = old_by[ident]["compute"]["ms_per_token"]
            c = cur["compute"]
            lines.append(f"| {ident} | {old_ms:.1f} | {c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, {c['hi80_ms']:.1f}] | {c['ms_per_token']-old_ms:+.1f} | {cur['memory']['rdram_highwater_bytes']:,} | SIM-EXTRAP; stream-fit.json |")
    lines += ["", "## INT4-only Pareto", "",
        "The primary front uses unique stored parameters versus median ms/token after RDRAM/SC64 feasibility filtering. It excludes INT2, INT8, INT4_ROW_SCALE, and any row with an `ANALYTIC-FROZEN-PREDICTION` kernel. INT4 Engram layout scenarios remain included with their scenario labels.", "",
        "### ≤667 ms/token", "", "| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |", "|---|---:|---:|---:|---|---|"]
    for r in p667:
        lines.append(f"| {r['id']} | {_fmt_m(r['parameters']['unique_total'])} | {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} [{r['compute']['lo80_ms']:.1f}, {r['compute']['hi80_ms']:.1f}] | {binding_resource(r)} | {r.get('scenario_label', LABEL)}; predictions.json stage provenance |")
    lines += ["", "### ≤1,000 ms/token", "", "| Candidate | Unique params | Active params/token | ms/token [80%] | Binding resource | Evidence / source |", "|---|---:|---:|---:|---|---|"]
    for r in p1000:
        lines.append(f"| {r['id']} | {_fmt_m(r['parameters']['unique_total'])} | {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} [{r['compute']['lo80_ms']:.1f}, {r['compute']['hi80_ms']:.1f}] | {binding_resource(r)} | {r.get('scenario_label', LABEL)}; predictions.json stage provenance |")
    pending = [r for r in rows if r["memory"]["rdram_feasible"] and r["memory"]["sc64_feasible"]
               and r["compute"]["ms_per_token"] <= 1000 and not _int4_row(r)]
    lines += ["", "### Pending ROM 1a kernel/scenario rows", "",
        "Rows below are feasible and below 1,000 ms/token but are not admitted to the INT4-only frontier because their kernel rates or execution terms remain frozen analytical predictions.", "",
        "| Candidate | Format / scenario | Unique params | Active params | ms/token [80%] | Binding resource | Evidence source |", "|---|---|---:|---:|---:|---|---|"]
    for r in pending:
        formats = ",".join(sorted(set(r.get("weight_formats", {}).values())))
        lines.append(f"| {r['id']} | {formats}; {r.get('scenario_label', '')} | {_fmt_m(r['parameters']['unique_total'])} | {_fmt_m(r['parameters']['active_per_token'])} | {r['compute']['ms_per_token']:.1f} [{r['compute']['lo80_ms']:.1f}, {r['compute']['hi80_ms']:.1f}] | {binding_resource(r)} | docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md |")
    lines += ["", "## Named anchors and family winners", "",
        "Family winners maximize unique parameters subject to both memory limits and the token-time ceiling; ties go to lower median latency. `PI B/token` counts SDRAM-to-RDRAM DMA bytes; the SD read's measured bus occupancy is listed separately in the result JSON.", "",
        "| Candidate | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|"]
    for ident, title in named:
        lines.append(named_line(ident, title))
    lines += ["", "### Best feasible INT4 row by family and budget", "",
        "| Budget | Family winner | ms/token [80%] | RDRAM B | SC64 payload B | SD B | PI B/token | Binding resource | Unique params | Active params/token | Trainer-ready | Evidence labels / source |", "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|"]
    family_names = [("family_A_engram_sd", "A — Engram on SD"),
                    ("family_B_resident_width", "B — resident width"),
                    ("family_C_moe_engram", "C — MoE + Engram"),
                    ("family_D_streamed_core", "D — ping-pong / streamed core")]
    bests: dict[str, dict[str, Any] | None] = {}
    plain_rows = [r for r in rows if not _is_variant(r)]
    variant_rows = [r for r in rows if _is_variant(r)]
    groups = [(family, label, plain_rows, family) for family, label in family_names]
    if v3:
        groups += [(family, label + (" ring_cr" if family.endswith("streamed_core") else " cr"), variant_rows,
                    family + "+variant") for family, label in family_names
                   if family in {"family_C_moe_engram", "family_D_streamed_core"}]
    for family, label, subset, key in groups:
        for budget in (667.0, 1000.0):
            r = _best_family_row(subset, family, budget)
            if budget == 1000.0:
                bests[key] = r
            lines.append(_capacity_row(r, f"≤{int(budget)} {label}"))
    lines += ["", "### Largest RDRAM-feasible resident width", "",
        "This width-only table applies the tied 8192×512 head. It reports the largest width passing RDRAM even if the combined SDRAM payload rule fails; the family-winner table above requires both limits.", "",
        "| Engram placement | Engram rows | Largest RDRAM-feasible shared FFN | RDRAM B | SC64 payload B | SD B | Full candidate feasible |", "|---|---:|---:|---:|---:|---:|---|"]
    for storage, mult in (("sdram", 1.5), ("sd", 6.0)):
        subset = [r for r in rows if r["family"] == "family_B_resident_width"
                  and r["memory"]["engram_storage"] == storage and r["config"]["shared_ffn_hidden"] in (1152,1216,1280,1344,1408,1536)
                  and r["memory"]["rdram_feasible"]]
        best = max(subset, key=lambda r:r["config"]["shared_ffn_hidden"]) if subset else None
        if best:
            eng = best["config"]["engram_v2"]
            table_bytes = math.ceil(sum(eng["rows"]) * eng["heads"] * eng["d_head"] * bytes_per_param("INT4"))
            lines.append(f"| {storage} {mult:g}x | {table_bytes:,} B | {best['config']['shared_ffn_hidden']} | {best['memory']['rdram_highwater_bytes']:,} | {best['memory']['sc64_payload_bytes']:,} | {best['memory']['sd_bytes']:,} | {'yes' if best['feasibility']['feasible'] else 'no'} |")
        else:
            lines.append(f"| {storage} {mult:g}x | — | none | — | — | — | no |")
    lines += ["", "## Placement for the best A+C and A+D rows", "",
        "RDRAM component totals are an analytic allocation around the measured SOL5 high-water. SC64 values are INT4 packed-code budgeting (0.53125 B/parameter); SD contains the Engram table. The per-pass D extension has no trainer implementation.", "",
        "| Combined family row | Tier | Contents | Bytes | Evidence |", "|---|---|---|---:|---|"]
    combos = [("family_C_moe_engram", "A+C"), ("family_D_streamed_core", "A+D")]
    if v3:
        combos += [("family_C_moe_engram+variant", "A+C cr"), ("family_D_streamed_core+variant", "A+D ring_cr")]
    for family, combo in combos:
        r = bests.get(family)
        if not r:
            lines.append(f"| {combo} | — | no feasible row at ≤1,000 ms/token | — | SIM; predictions.json |")
            continue
        for name, nbytes in r["memory"]["rdram_components"].items():
            if nbytes:
                lines.append(f"| {combo} {r['id']} | RDRAM | {name} | {nbytes:,} | SIM-EXTRAP; capacity_candidates_v1.py |")
        for name, nbytes in r["memory"]["sc64_payload_components"].items():
            if nbytes:
                lines.append(f"| {combo} {r['id']} | SC64 SDRAM | {name} | {nbytes:,} | ANALYTIC INT4 packed bytes; predictions.json |")
        lines.append(f"| {combo} {r['id']} | SD | Engram table | {r['memory']['sd_bytes']:,} | ANALYTIC INT4 table size; MEASURED-PHYS read path; docs/research_notes/2026-10-17_sd_measured_v1.md |")
    if v3:
        lines += _v3_insample_and_stretch_sections(rows, p667, p1000, family_names, plain_rows, variant_rows)
    lines += ["", "## Trainer expressibility checks", "",
        "Tiny CPU forward passes, no training, instantiate `T64CSConfig` and `T64CSHybrid` with an `engram_v2` table for each family. Family C uses `use_moe=True` and `prev_token`; family D uses `core_resident=False`, two groups, and `[2,2]` loops. The optional per-pass FFN-bank extension is not a config field and is separately marked unsupported.", "",
        "| Family | Result | Detail | Source |", "|---|---|---|---|"]
    for family in ("A", "B", "C", "D", "D_streamed_per_pass_ffn_extension"):
        item = trainer_checks[family]
        lines.append(f"| {family} | {'PASS' if item['pass'] else 'FAIL/unsupported'} | {item.get('logits_shape', item.get('reason', item.get('error', '')))} | {item['source']} |")
    lines += ["", "## Provenance and limitations", "",
        f"Resident calibration: `MEASURED-PHYS` SOL5 strict capture; source SHA-256 `{calibration['sources']['sol5_strict_sha256']}`; in-sample reproduction {calibration['in_sample_reproduction']['predicted_total_ms']:.3f} ms vs {calibration['in_sample_reproduction']['measured_ms']:.3f} ms ({calibration['in_sample_reproduction']['residual_pct']:+.3f}%). Stream fit source SHA-256 `{stream_fit['source_sha256']}`; three-size same-capture leave-one-out results are not independent held-out validation. No candidate row has held-out physical end-to-end validation.",
        "The existing v1 results and calibration files are preserved byte-for-byte. `predictions.json` includes the recalculated calibration/stream-fit snapshots and input hashes for this code revision. SC64 payload uses the task's packed INT4 storage convention; the trainer exporter still requires byte-contract binding before ROM builds. SD table capacity and SD read placement are analytic architecture assumptions, with measured read latency and PI serialization inputs. SD Engram runtime and clustered hash training remain open implementation work.",
        "LoRA and per-layer embedding projection timings are `LOWER BOUND (pure MAC)`; router/top-k CPU costs are `ANALYTIC-SCENARIO`; other uncalibrated shapes are `SIM-EXTRAP`. See each stage's `evidence_label` and `source` in `codesign/results/capacity-candidates-" + ("v3" if v3 else "v2") + "/predictions.json`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def _corr_cells(r: dict[str, Any], budget: float) -> tuple[str, str]:
    corr = in_sample_correction(r)
    if corr is None:
        return "= SIM (family passed held-out unadjusted)", "yes" if r["compute"]["ms_per_token"] <= budget else "no"
    return f"{corr['ms']:.1f} ({corr['rule']})", "yes" if corr["ms"] <= budget else "**no**"


def _v3_insample_and_stretch_sections(rows: list[dict[str, Any]], p667: list[dict[str, Any]], p1000: list[dict[str, Any]],
                                      family_names: list[tuple[str, str]], plain_rows: list[dict[str, Any]],
                                      variant_rows: list[dict[str, Any]]) -> list[str]:
    lines = ["", "## In-sample residual check of the strict frontier and family winners", "",
             f"Primary numbers are SIM v2.3 (`494c7c1`) without any held-out correction. The column below applies the measured "
             f"held-out residual of the row's family: MoE x{MOE_INSAMPLE_FACTOR:.4f} (MoE v3 worst case t2, b2c3391) and ring exposed core PI wait "
             f"x{RING_WAIT_INSAMPLE_FACTOR:.3f} (X5 v3, 8f2b14a). Both are {INSAMPLE_LABEL}; they are a sensitivity check, not a "
             "new prediction. Families A, B and depth-1 D passed their held-out checks within 2.2% and are left unadjusted.", "",
             "| Budget | Candidate | SIM v2.3 ms [80%] | In-sample corrected ms | Under budget after correction |",
             "|---|---|---:|---|---|"]
    seen = set()
    for budget, front in ((667.0, p667), (1000.0, p1000)):
        winners = [_best_family_row(subset, fam, budget) for fam, _ in family_names for subset in (plain_rows, variant_rows)]
        for r in list(front) + [w for w in winners if w is not None]:
            if (budget, r["id"]) in seen:
                continue
            seen.add((budget, r["id"]))
            cell, ok = _corr_cells(r, budget)
            c = r["compute"]
            lines.append(f"| ≤{int(budget)} | {r['id']} | {c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, {c['hi80_ms']:.1f}] | {cell} | {ok} |")
    lines += ["", "## Memory-stretch tier (owner 2026-10-19 23:5x)", "",
              "Owner: \"Let's allow things that slightly violate memory - we may find other optimizations later or very slightly "
              "detune the model at the end. This is important.\" Stretch rows may exceed the strict limits by up to "
              f"{int(STRETCH_FRACTION * 100)}%: RDRAM high-water <= {int(RDRAM_LIMIT * (1 + STRETCH_FRACTION)):,} B (strict "
              f"{RDRAM_LIMIT:,} B; physical 8,388,608 B) and SC64 payload + 8 MiB reserve <= "
              f"{int(SC64_BYTES * (1 + STRETCH_FRACTION)):,} B (strict {SC64_BYTES:,} B; the stretch eats into the 8 MiB "
              "reserve, payload stays under the physical 64 MiB). The strict frontier above is unchanged; this frontier admits "
              "both tiers and marks each row. Recovery levers are ANALYTIC: the FFN detune is the width cut that frees the "
              "overshoot at the row's RDRAM copy count; placement savings and the 9th bit are not measured yet.", ""]
    for budget in (667.0, 1000.0):
        front = pareto_int4(rows, budget, stretch=True)
        lines += [f"### Stretch INT4 frontier ≤{int(budget)} ms/token", "",
                  "| Candidate | Tier | Unique params | Active params/token | ms/token [80%] | In-sample corrected ms | RDRAM B | Overshoot and recovery |",
                  "|---|---|---:|---:|---:|---|---:|---|"]
        for r in front:
            tier = "strict" if _mem_ok(r) else "stretch"
            c, m, p = r["compute"], r["memory"], r["parameters"]
            lines.append(f"| {r['id']} | {tier} | {_fmt_m(p['unique_total'])} | {_fmt_m(p['active_per_token'])} | "
                         f"{c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, {c['hi80_ms']:.1f}] | {_corr_cells(r, budget)[0]} | "
                         f"{m['rdram_highwater_bytes']:,} | {stretch_recovery(r) if tier == 'stretch' else '—'} |")
        lines.append("")
    lines += ["### Stretch family winners (rows that only the stretch tier admits)", "",
              "| Budget | Family | Stretch winner | ms/token [80%] | In-sample corrected ms | Unique params | Active params/token | Strict winner (unique params) | Overshoot and recovery |",
              "|---|---|---|---:|---|---:|---:|---|---|"]
    for budget in (667.0, 1000.0):
        for fam, label in family_names:
            for subset, tag in ((plain_rows, ""), (variant_rows, " (variant)")):
                strict_w = _best_family_row(subset, fam, budget)
                w = _best_family_row(subset, fam, budget, stretch=True)
                if w is None or _mem_ok(w) or (strict_w is not None and strict_w["id"] == w["id"]):
                    continue
                c, p = w["compute"], w["parameters"]
                sw = f"{strict_w['id']} ({_fmt_m(strict_w['parameters']['unique_total'])})" if strict_w else "none"
                lines.append(f"| ≤{int(budget)} | {label}{tag} | {w['id']} | {c['ms_per_token']:.1f} [{c['lo80_ms']:.1f}, "
                             f"{c['hi80_ms']:.1f}] | {_corr_cells(w, budget)[0]} | {_fmt_m(p['unique_total'])} | "
                             f"{_fmt_m(p['active_per_token'])} | {sw} | {stretch_recovery(w)} |")
    return lines


def binding_resource(row: dict[str, Any]) -> str:
    c=row["compute"]; m=row["memory"]
    vals={"RSP GEMV+head":c["resource_ms"]["rsp_gemv_head"],"attention RSP":c["resource_ms"]["attention_rsp"],
          "CPU stages":c["resource_ms"]["cpu_stages"],"PI wait":c["resource_ms"]["pi_wait"]}
    b=max(vals,key=vals.get)
    if not m["rdram_feasible"]: return "RDRAM infeasible"
    if not m["sc64_feasible"]: return "SC64 SDRAM infeasible"
    return b


def _write_calibration_if_absent_or_identical(path: Path, content: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return "identical" if path.read_text() == content else "preserved-existing-different"
    path.write_text(content)
    return "written-absent"


def run(out_dir: Path, candidate_input: Path | None = None,
        report_path: Path | None = None, sim_version: str | None = None,
        engram_calibration: str = "v3-frozen") -> dict[str, Any]:
    sim_version = sim_version or SIM_VERSION
    schema_tag = "v2.3" if sim_version == "v2.3" else "v2.1"
    strict = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_cached_wait_run2/strict.json")
    resume = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/decoder_analysis_resume_20261016_v2.json")
    stream_path = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_stream_run3/strict.json")
    old_cal = ROOT / "codesign/results/e2e-stage-primitives-v1/calibration.json"
    calibration=calibrate_sol5(strict,resume,old_cal,stream_path)
    stream_fit=calibrate_stream(stream_path)
    out_dir.mkdir(parents=True,exist_ok=True)
    cal_out = out_dir.parent/"e2e-stage-primitives-sol5-v1"/"calibration.json"
    fit_out = out_dir.parent/"e2e-stage-primitives-sol5-v1"/"stream-fit.json"
    cal_write_status = _write_calibration_if_absent_or_identical(
        cal_out, json.dumps(calibration,indent=2,sort_keys=True)+"\n")
    fit_write_status = _write_calibration_if_absent_or_identical(
        fit_out, json.dumps(stream_fit,indent=2,sort_keys=True)+"\n")
    if candidate_input is None:
        candidates=generate_candidates()
    else:
        loaded=json.loads(candidate_input.read_text())
        candidates=loaded if isinstance(loaded,list) else loaded.get("candidates")
        if not isinstance(candidates,list):
            raise ValueError("candidate input must be a JSON list or an object with a candidates list")
        candidates=json.loads(json.dumps(candidates))
        for i,candidate in enumerate(candidates):
            candidate.setdefault("id",f"input_{i:04d}")
            candidate.setdefault("family","custom")
            candidate.setdefault("weight_formats",{"resident":"INT4","streamed":"INT4","experts":"INT4","lookup":"INT4"})
            candidate.setdefault("extensions",{})
            candidate["config"]={**_config(),**candidate["config"]}
    (out_dir/"candidates.json").write_text(json.dumps({"schema":"tensor64-capacity-candidates-"+schema_tag,"label":LABEL,"candidates":candidates},indent=2,sort_keys=True)+"\n")
    results=[evaluate_candidate(c,calibration,stream_fit,sim_version=sim_version,engram_calibration=engram_calibration)
             for c in candidates]
    base=next((c for c in candidates if c["id"]=="R0"),None)
    scenarios=add_scenario_rows(base,calibration,stream_fit) if base else []
    results.extend(scenarios)
    if sim_version == "v2.3":
        for r in results:
            r["in_sample_correction"] = in_sample_correction(r)
    speculative=speculative_table(base,calibration,stream_fit) if base else []
    checks = trainer_expressibility_smoke()
    output={"schema":"tensor64-capacity-candidate-results-"+schema_tag,"sim_version":sim_version,"label":LABEL,
            "engram_calibration":{"version":engram_calibration,"ms":ENGRAM_CALIBRATIONS[engram_calibration]},
            "calibration_path":"codesign/results/e2e-stage-primitives-sol5-v1/calibration.json",
            "stream_fit_path":"codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json",
            "calibration_file_policy":{"calibration":cal_write_status,"stream_fit":fit_write_status,
                "stored_calibration_sha256":sha256(cal_out) if cal_out.exists() else None,
                "stored_stream_fit_sha256":sha256(fit_out) if fit_out.exists() else None},
            "calibration_snapshot":calibration,"stream_fit_snapshot":stream_fit,
            "candidate_count":len(candidates),"results":results,
            "kernel_rate_inputs":KERNEL_RATES,
            "speculative_batch_k":speculative,"pareto_1000_ids":[r["id"] for r in pareto(results,1000)],
            "pareto_667_ids":[r["id"] for r in pareto(results,667)],
            "pareto_int4_1000_ids":[r["id"] for r in pareto_int4(results,1000)],
            "pareto_int4_667_ids":[r["id"] for r in pareto_int4(results,667)],
            "pareto_int4_stretch_1000_ids":[r["id"] for r in pareto_int4(results,1000,stretch=True)],
            "pareto_int4_stretch_667_ids":[r["id"] for r in pareto_int4(results,667,stretch=True)],
            "trainer_expressibility_smoke":checks}
    (out_dir/"predictions.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    write_candidate_table(out_dir/"candidate_rows.md",results)
    if report_path is not None:
        if sim_version == "v2.3":
            _write_report_v2(report_path,results,calibration,stream_fit,checks,
                             title="Capacity candidates Pareto v3 (W1 capacity screen v3, SIM v2.3)",v3=True)
        else:
            _write_report_v2(report_path,results,calibration,stream_fit,checks)
    return {"r0":calibration["in_sample_reproduction"],"stream_loo":stream_fit["leave_one_out"],
            "candidate_count":len(candidates),"pareto_1000":len(output["pareto_1000_ids"]),
            "pareto_667":len(output["pareto_667_ids"]),
            "pareto_int4_1000":len(output["pareto_int4_1000_ids"]),
            "pareto_int4_667":len(output["pareto_int4_667_ids"]),
            "artifacts":[str(out_dir/"candidates.json"),str(out_dir/"predictions.json"),str(out_dir/"candidate_rows.md")]}


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir",type=Path,default=ROOT/"codesign/results/capacity-candidates-v2")
    ap.add_argument("--candidates",type=Path,help="custom candidate JSON list; omit to generate the W1 sweep")
    ap.add_argument("--sim-version",choices=("v2.2","v2.3"),default=SIM_VERSION,
                    help="v2.2 reproduces the frozen pre-2026-10-19 predictions; v2.3 is the default")
    ap.add_argument("--report",type=Path,help="write the candidate report to this path; existing v1 reports are never rewritten implicitly")
    ap.add_argument("--engram-calibration",choices=sorted(ENGRAM_CALIBRATIONS),default="v3-frozen",
                    help="v3-frozen = 8.070 ms proxy (reproduces frozen v3 predictions); sol11 = 6.68 ms MEASURED-PHYS real Engram v2")
    a=ap.parse_args()
    print(json.dumps(run(a.out_dir,a.candidates,a.report,a.sim_version,a.engram_calibration),indent=2))


if __name__=="__main__": main()
