#!/usr/bin/env python3
"""Checks on ChatGPT thread 17 (looped and weight-shared depth). CPU only, deterministic, ANALYTIC.

Reproduces the report's arithmetic (break-even floors, ledgers, expert/head/KV sums), ties its per-pass
PI-versus-RSP ratio to the repo's tile geometry and to the G5L2 physical-model CSV, and adds the PHYS anchor
the report missed: the SOL5 decoder is already a resident looped core (3 physical layers x 4 loops).
Every millisecond here is a resource-occupancy floor or a recomputation of a recorded number, not a prediction.
Constants (all cited in docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md, rows T17-*):
  B = 19.462e6 B/s fast-PI DMA (fast_pi_headroom_v1), G = 120.662e6 MAC/s SOL5 stage rate, 62.5 MHz RSP clock.
"""
import json
from pathlib import Path

B = 19.462e6
G = 120.662e6
RSP_HZ = 62.5e6
Q = 0.5  # INT4 code bytes per weight

D, QH, KVH, HD, FFN = 512, 8, 2, 64, 1536  # Q16 compact trunk (2026-10-24_q16_compact_trunk_manifest_v1.md)
MANIFEST_NONEMBED = 15_081_472
LAYERS = 5
STAGE_CLK_PER_TILE = 1060.82   # SOL5 stage, PHYS-derived
TILE_MACS = 2048               # one 32-row x 64-column tile
TILE_CODE_BYTES = 1024         # 1 KiB of INT4 weights per tile (test_rsp_probe_ares_table_v1.py:40)
TILE_SCALE_BYTES = 8           # four 2 B scales per tile (8 rows x 64 columns each)


def attn_weights(d=D, qh=QH, kvh=KVH, hd=HD):
    return d * qh * hd + 2 * d * kvh * hd + qh * hd * d


def block_weights(ffn=FFN):
    return attn_weights() + 3 * D * ffn


def table(k=2, rs=(1, 2, 3, 4)):
    w = block_weights()
    rows = []
    for r in rs:
        m = k * r * w                      # projection MACs per token
        unshared_codes = k * r * w * Q     # an unshared 2R-block trunk streams every block
        loop_codes = k * w * Q
        c, i_un, i_loop = m / G * 1e3, unshared_codes / B * 1e3, loop_codes / B * 1e3
        rows.append({
            "R": r, "unique_params": k * w, "unshared_codes_B": unshared_codes,
            "C_ms": round(c, 1), "I_unshared_ms": round(i_un, 1), "I_loop_ms": round(i_loop, 1),
            "floor_unshared_ms": round(max(c, i_un), 1), "floor_loop_streamed_once_ms": round(max(c, i_loop), 1),
            "floor_loop_pinned_ms": round(c, 1),
            "saving_pinned_ms": round(max(c, i_un) - c, 1),
            "saving_streamed_once_ms": round(max(c, i_un) - max(c, i_loop), 1),
        })
    return rows


def ledgers():
    w = block_weights()
    expert = 3 * D * 640
    kv_per_tok_layer = 2 * KVH * HD  # INT8 K and V
    head_full, head_r128 = 16384 * D, 16384 * 128 + 128 * D
    packed_engram, other = 433.715e6, expert * 48 * Q
    return {
        "attn_weights": attn_weights(), "ffn_weights": 3 * D * FFN, "block_weights": w,
        "five_blocks": LAYERS * w, "manifest_remainder_over_five_blocks": MANIFEST_NONEMBED - LAYERS * w,
        "block_int4_codes_B": int(w * Q), "core2_codes_B": int(2 * w * Q),
        "kv_B_per_token_layer": kv_per_tok_layer, "kv_4_virtual_layers_ctx256_B": 4 * 256 * kv_per_tok_layer,
        "kv_6_virtual_layers_ctx256_B": 6 * 256 * kv_per_tok_layer,
        "head_full_params": head_full, "head_full_codes_B": int(head_full * Q),
        "head_rank128_params": head_r128, "head_rank128_codes_B": int(head_r128 * Q),
        "expert_weights": expert, "experts48_weights": 48 * expert, "experts48_codes_B": int(48 * expert * Q),
        "top2_macs": 2 * expert, "top2_code_B": int(2 * expert * Q),
        "top2_pi_ms": round(2 * expert * Q / B * 1e3, 1), "top2_rsp_ms": round(2 * expert / G * 1e3, 1),
        "router_coeffs": D * 48, "adapter_rank8_params": 2 * D * 8,
        "useful_bytes_hybrid_MB": round((packed_engram + other + 4.1e6) / 1e6, 1),
        "equal_param_width_factor": round(3 ** 0.5, 3),
    }


def tile_consistency():
    """Report's PI/GEMV ratio per pass versus the repo tile geometry and the G5L2 CSV."""
    tile_b = TILE_CODE_BYTES + TILE_SCALE_BYTES
    pi_clk = tile_b / B * RSP_HZ
    ratio_tile = pi_clk / STAGE_CLK_PER_TILE
    ratio_report = (Q / B) / (1 / G)           # I / C for one pass, from the report's notation
    pack_record, packs, passes = 1_378_688, 10, 2   # G5L2 (weight_check_price_v1.CONFIGS)
    csv_pi_busy, csv_rsp_busy = 712.805, 471.587    # 2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv p5_steady
    tile_execs = 1328 * packs * passes
    return {
        "tile_bytes": tile_b, "pi_clk_per_tile": round(pi_clk, 1), "stage_clk_per_tile": STAGE_CLK_PER_TILE,
        "pi_over_rsp_one_pass_tile": round(ratio_tile, 3), "pi_over_rsp_one_pass_report": round(ratio_report, 3),
        "pi_over_rsp_two_pass_tile": round(pi_clk / (2 * STAGE_CLK_PER_TILE), 3),
        "g5l2_stream_bytes": pack_record * packs, "g5l2_pi_ms_at_B": round(pack_record * packs / B * 1e3, 1),
        "g5l2_csv_pi_busy_ms": csv_pi_busy,
        "g5l2_rsp_tile_ms": round(tile_execs * STAGE_CLK_PER_TILE / RSP_HZ * 1e3, 1), "g5l2_csv_rsp_busy_ms": csv_rsp_busy,
        "g5l2_csv_pi_over_rsp": round(csv_pi_busy / csv_rsp_busy, 3),
    }


def sol5_anchor():
    """The SOL5 decoder: 3 physical layers x 4 shared loops, FFN 1024, K/V computed in the first loop only."""
    k, r, ffn = 3, 4, 1024
    per_layer = attn_weights() + 3 * D * ffn
    kv = 2 * D * KVH * HD
    core = k * per_layer
    macs_full = r * core
    macs_prod = macs_full - k * (r - 1) * kv
    head = 4_194_304
    wall_ms, rsp_call_ms, cpu_ms = 439.815, 270.383, 168.846   # PHYS, budget sheet
    gemv_ms = macs_prod / G * 1e3
    return {
        "core_params": core, "macs_all_loops_independent_kv": macs_full, "macs_kv_first_loop_only": macs_prod,
        "recorded_body_macs": 25_559_040, "head_macs": head,
        "gemv_floor_body_ms": round(gemv_ms, 1), "gemv_floor_body_plus_head_ms": round(gemv_ms + head / 121.866e6 * 1e3, 1),
        "phys_wall_ms": wall_ms, "wall_over_body_floor": round(wall_ms / gemv_ms, 3),
        "wall_over_body_plus_head_floor": round(wall_ms / (gemv_ms + head / 121.866e6 * 1e3), 3),
        "rsp_call_plus_cpu_ms": round(rsp_call_ms + cpu_ms, 3),
        "resident_core_codes_B": int(core * Q), "phys_rdram_high_water_B": 6_498_368,
    }


def run():
    return {"table": table(), "ledgers": ledgers(), "tile_consistency": tile_consistency(), "sol5_anchor": sol5_anchor()}


if __name__ == "__main__":
    res = run()
    (Path(__file__).resolve().parent / "break_even_v1_RESULT.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
