"""SCO-143 ANALYTIC / UNCLEAN cost arithmetic; no model or hardware execution.

All architecture/hardware inputs come from the assignment or explicit sensitivity
assumptions. Decimal MB for PI; binary KiB/MiB for allocations. MAC != FLOP.
"""
import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V, D, L, C, RANK = 16384, 512, 10, 256, 128
PI = 5_000_000
STREAM_EXAMPLE = 5_000_000  # sensitivity only, NOT measured active bytes
HEAD_MAC = D * RANK + RANK * V
PROJECTION_MAC = L * 4 * D * D  # full MHA; replace for actual GQA
ATTENTION_MAC = 2 * L * D * C  # QK + AV, total prefix + block == 256
STRUCTURAL_MAC = HEAD_MAC + PROJECTION_MAC + ATTENTION_MAC


def speculative_commits(m, p):
    # m-1 draft tokens, plus correction/bonus from the target. IID p is a toy.
    return sum(p ** i for i in range(m))


rows = []
for b, k in [(1, 1)] + [(b, k) for b in (4, 8, 16) for k in (4, 8)]:
    for j in ((0,) if b == 1 else (0, 1)):
        passes = k + j
        g = b / passes
        stream_per_token = STREAM_EXAMPLE / g
        rows.append({
            "mode": "AR" if b == 1 else "block_diffusion",
            "B": b, "K": k, "J": j,
            "commits_per_forward_phi1": g,
            "stream_MB_per_token_S5MB_r1_phi1": stream_per_token / 1e6,
            "PI_only_tps_ceiling_S5MB_r1_phi1": PI / stream_per_token,
            "linear_MAC_multiplier": passes,
            "structural_MMAC_per_token_no_FFN_router": STRUCTURAL_MAC * passes / 1e6,
        })

spec = [
    {"M": m, "p": p, "expected_commits": speculative_commits(m, p)}
    for m in (4, 8, 16) for p in (0.5, 0.8, 0.9)
]

memory = []
for b in (4, 8, 16):
    memory.append({
        "B": b,
        "int8_current_block_KV_all_10_depths_bytes": 2 * L * b * D,
        "int16_score_matrix_8_heads_to_total256_bytes": 2 * 8 * b * C,
        "int16_intrablock_scores_8_heads_bytes": 2 * 8 * b * b,
        "int16_logits_bytes": 2 * b * V,
        "int16_layer_QKV_bytes": 3 * b * D * 2,
    })

tile = {1: 1158, 2: 1821, 4: 3147, 8: 5799}
checks = {
    "B8_K4_J0_g2": math.isclose(8 / 4, 2),
    "B8_K4_J1_g1_6": math.isclose(8 / 5, 1.6),
    "B16_K4_J1_g3_2": math.isclose(16 / 5, 3.2),
    "spec_M4_p0_8": math.isclose(speculative_commits(4, .8), 2.952),
    "spec_p0_guarantees_one": speculative_commits(8, 0) == 1,
    "spec_p1_commits_M": speculative_commits(8, 1) == 8,
    "int8_cache_2_5MiB": 2 * L * C * D == 2.5 * 2**20,
    "rank_head_MAC": HEAD_MAC == 2162688,
    "structural_MAC": STRUCTURAL_MAC == 15269888,
    "B16_scores_fill_DMEM_alone": 2 * 8 * 16 * 16 == 4096,
    "monotonic_spec": all(speculative_commits(8, p) < speculative_commits(8, p + .1)
                          for p in (.1, .2, .3, .4, .5, .6, .7)),
    "MoE_uniform_E8_top1_B8_union": math.isclose(8 * (1 - (7 / 8) ** 8), 5.251128673553467),
}
assert all(checks.values()), checks

result = {
    "issue": "SCO-143", "evidence_label": "ANALYTIC", "data_status": "UNCLEAN",
    "residuals": ["No Tensor64 weights or traces", "No quality or acceptance measurement",
                  "PI rung is assignment-supplied, not calibrated here",
                  "MoE union, cache finalization, loop reload and allocation unresolved",
                  "No training corpus audited or consumed; inherited contamination unknown"],
    "inputs": {"V": V, "d": D, "logical_depth": L, "total_context": C,
               "rank": RANK, "PI_bytes_per_s": PI, "illustrative_stream_bytes": STREAM_EXAMPLE},
    "head_MAC_per_position": HEAD_MAC,
    "projection_MAC_per_position_full_MHA": PROJECTION_MAC,
    "attention_MAC_per_position": ATTENTION_MAC,
    "structural_MAC_per_position_no_FFN_router": STRUCTURAL_MAC,
    "cost_rows": rows, "speculative_IID_sensitivity": spec, "memory_rows": memory,
    "KV_int8_bytes_full_context": 2 * L * C * D,
    "KV_int16_bytes_full_context": 4 * L * C * D,
    "tile_time_ratio": {m: ticks / tile[1] for m, ticks in tile.items()},
    "tile_cost_per_committed_B8_K4_J0_relative_AR": 4 * tile[8] / tile[1] / 8,
    "full_90M_raw_weight_bytes": {"INT4": 90_000_000 / 2, "Q6": 90_000_000 * .75},
    "checks": checks,
}
(ROOT / "cost_model_output.json").write_text(json.dumps(result, indent=2) + "\n")
buf = io.StringIO()
writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
writer.writeheader()
writer.writerows(rows)
(ROOT / "cost_table.csv").write_text(buf.getvalue())
print(json.dumps({"status": "passed", "check_count": len(checks),
                  "cost_rows": len(rows), "classification": "ANALYTIC",
                  "hardware_inference_training": "not run"}, indent=2))
