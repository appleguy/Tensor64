#!/usr/bin/env python3
"""L18 Group Audit: Parameter partitioning and routing under NorMuon/AdamW split.

Audits full-size model architectures on torch.device("meta"):
(1) Dense looped + Engram v2 (L255 recipe shape)
(2) MoE 8x512 shared + prev_token router (W5E X3) and MoE 32x512 (cloud ladder C2)
(3) Engram v1 (use_engram) vs Engram v2
(4) 817M arm (W5P_X2_engram12x_sd_50m)
(5) Wave40 arms (queue_long_v2_append_wave40_g2_first_wave_v1.json: G2W1_X0, G2W1_C3p, G2W1_COMBOnoC4, G2W1_COMBO_C4)
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import param_groups

DATA_OUT_DIR = REPO_ROOT / "docs" / "research_notes" / "data"

ARCH_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "1_dense_looped_engram_v2_L255",
        "category": "Dense Looped + Engram v2 (L255)",
        "source": "W5P_X0_ctrl_L255recipe_50m / L255 recipe",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 1024,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
        },
    },
    {
        "name": "2a_moe_8x512_shared_prevtoken_w5e_x3",
        "category": "MoE 8x512 Shared + prev_token router",
        "source": "queue_long_v2_append_wave35_w5e_moe_prevtokenearly_v1.json (W5E X3)",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 512,
            "use_engram": False,
            "use_moe": True,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
            "num_experts": 8,
            "expert_ffn_hidden": 512,
            "top_k": 1,
            "route_mode": "per_layer",
            "moe_route_source": "prev_token_early",
            "moe_telemetry": True,
        },
    },
    {
        "name": "2b_moe_32x512_cloud_ladder_c2",
        "category": "MoE 32x512 (Cloud Ladder C2)",
        "source": "capacity_ladder_v1.json (C2_moe32x512) / W5E X4",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 512,
            "use_engram": False,
            "use_moe": True,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
            "num_experts": 32,
            "expert_ffn_hidden": 512,
            "top_k": 1,
            "route_mode": "per_layer",
            "moe_route_source": "prev_token_early",
            "moe_telemetry": True,
        },
    },
    {
        "name": "3a_engram_v1",
        "category": "Engram v1 (legacy use_engram)",
        "source": "T64CSConfig baseline with use_engram=True",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 1024,
            "use_engram": True,
            "engram_slots": 524287,
            "engram_dim": 256,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": None,
        },
    },
    {
        "name": "3b_engram_v2",
        "category": "Engram v2 (L255 shape)",
        "source": "L255 recipe engram_v2 (orders [2,3], rows [147456, 245760])",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 1024,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
        },
    },
    {
        "name": "4_817M_arm_W5P_X2_engram12x_sd_50m",
        "category": "817M Arm (Engram 12x SD)",
        "source": "experiments/t64_quality/w5_codesign_proxy_ladder_v1.json (W5P_X2_engram12x_sd_50m)",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 1024,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [1179648, 1966080],
                "table_bits": 4,
                "seed": 0,
            },
        },
    },
    {
        "name": "5a_wave40_G2W1_X0",
        "category": "Wave40: G2W1_X0",
        "source": "queue_long_v2_append_wave40_g2_first_wave_v1.json (G2W1_X0_s1996)",
        "arch": {
            "core_resident": True,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 4,
            "n_groups": 1,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 3,
            "shared_ffn_hidden": 1024,
            "use_engram": false if "false" in locals() else False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
        },
    },
    {
        "name": "5b_wave40_G2W1_C3p_3x2x2",
        "category": "Wave40: G2W1_C3p_3x2x2 (3 groups x 2 physical x 2 loops)",
        "source": "queue_long_v2_append_wave40_g2_first_wave_v1.json (G2W1_C3p_3x2x2)",
        "arch": {
            "core_resident": False,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 2,
            "n_groups": 3,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 2,
            "shared_ffn_hidden": 1024,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [147456, 245760],
                "table_bits": 4,
                "seed": 0,
            },
            "loops_per_group": [2, 2, 2],
        },
    },
    {
        "name": "5c_wave40_G2W1_COMBOnoC4",
        "category": "Wave40: G2W1_COMBOnoC4 (3x2x2 + Engram 12x)",
        "source": "queue_long_v2_append_wave40_g2_first_wave_v1.json (G2W1_COMBOnoC4)",
        "arch": {
            "core_resident": False,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 2,
            "n_groups": 3,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 2,
            "shared_ffn_hidden": 1024,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [1179648, 1966080],
                "table_bits": 4,
                "seed": 0,
            },
            "loops_per_group": [2, 2, 2],
        },
    },
    {
        "name": "5d_wave40_G2W1_COMBO_C4",
        "category": "Wave40: G2W1_COMBO_C4 (3x2x2 + Engram 12x + FFN 1344)",
        "source": "queue_long_v2_append_wave40_g2_first_wave_v1.json (G2W1_COMBO_C4)",
        "arch": {
            "core_resident": False,
            "d_model": 512,
            "head_dim": 64,
            "kv_share_loops": True,
            "loops": 2,
            "n_groups": 3,
            "n_heads": 8,
            "n_kv_heads": 2,
            "n_physical_layers": 2,
            "shared_ffn_hidden": 1344,
            "use_engram": False,
            "use_moe": False,
            "engram_after_step": 0,
            "engram_v2": {
                "orders": [2, 3],
                "heads": 4,
                "d_head": 64,
                "rows": [1179648, 1966080],
                "table_bits": 4,
                "seed": 0,
            },
            "loops_per_group": [2, 2, 2],
        },
    },
]


def audit_model(entry: Dict[str, Any]) -> Dict[str, Any]:
    arch = dict(entry["arch"])
    cfg = T64CSConfig(**arch)

    with torch.device("meta"):
        model = T64CSHybrid(cfg)

    p_to_name = {p: n for n, p in model.named_parameters()}
    name_to_p = {n: p for n, p in model.named_parameters()}
    all_params_set = set(model.parameters())
    total_params = sum(p.numel() for p in all_params_set)
    total_bytes_bf16 = total_params * 2

    groups = param_groups(model, wd=0.1, engram_lr_mult=5.0)
    decay, no_decay, engram = groups

    normuon_params = [p for p in decay["params"] if p.ndim == 2]
    other_decay_params = [p for p in decay["params"] if p.ndim != 2]
    no_decay_params = list(no_decay["params"])
    engram_params = list(engram["params"])

    set_normuon = set(normuon_params)
    set_other_decay = set(other_decay_params)
    set_no_decay = set(no_decay_params)
    set_engram = set(engram_params)

    # Validation: set arithmetic
    union_assigned = set_normuon | set_other_decay | set_no_decay | set_engram
    is_complete = (union_assigned == all_params_set)
    dropped_params = [p_to_name[p] for p in (all_params_set - union_assigned)]

    # Disjointness check
    overlaps = []
    pairs = [
        ("normuon", "other_decay", set_normuon & set_other_decay),
        ("normuon", "no_decay", set_normuon & set_no_decay),
        ("normuon", "engram", set_normuon & set_engram),
        ("other_decay", "no_decay", set_other_decay & set_no_decay),
        ("other_decay", "engram", set_other_decay & set_engram),
        ("no_decay", "engram", set_no_decay & set_engram),
    ]
    for g1, g2, inter in pairs:
        if inter:
            overlaps.append({"pair": f"{g1} & {g2}", "count": len(inter), "names": [p_to_name[p] for p in inter]})

    # Counts and bytes
    n_normuon = sum(p.numel() for p in set_normuon)
    n_other_decay = sum(p.numel() for p in set_other_decay)
    n_no_decay = sum(p.numel() for p in set_no_decay)
    n_engram = sum(p.numel() for p in set_engram)
    n_adamw_total = n_other_decay + n_no_decay + n_engram

    normuon_frac = n_normuon / total_params if total_params else 0.0
    adamw_frac = n_adamw_total / total_params if total_params else 0.0

    # Flagged 2-D weights in NorMuon that are NOT attention/FFN core matrices
    # Core attention matrices: attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
    # Core FFN matrices: shared_ffn.gate_proj, shared_ffn.up_proj, shared_ffn.down_proj, ffn.gate_proj...
    flagged_2d_weights = []
    for p in set_normuon:
        n = p_to_name[p]
        is_core_attn = any(sub in n for sub in (".attn.q_proj.", ".attn.k_proj.", ".attn.v_proj.", ".attn.o_proj."))
        is_core_ffn = any(sub in n for sub in (".shared_ffn.gate_proj.", ".shared_ffn.up_proj.", ".shared_ffn.down_proj.",
                                               ".ffn.gate_proj.", ".ffn.up_proj.", ".ffn.down_proj."))
        if not (is_core_attn or is_core_ffn):
            flagged_2d_weights.append({
                "name": n,
                "shape": list(p.shape),
                "numel": p.numel(),
                "bytes_bf16": p.numel() * 2,
                "description": ("Router gate weight" if "router" in n else
                                "Engram projection" if "engram" in n else
                                "Factorized head" if "head" in n else "Other 2D weight"),
            })

    # Flagged 3-D MoE expert tensors that go to AdamW (p.ndim == 3 in decay)
    flagged_3d_moe_experts = []
    for p in set_other_decay:
        n = p_to_name[p]
        if "expert" in n and p.ndim == 3:
            flagged_3d_moe_experts.append({
                "name": n,
                "shape": list(p.shape),
                "numel": p.numel(),
                "bytes_bf16": p.numel() * 2,
                "fraction_of_total_params": p.numel() / total_params if total_params else 0.0,
            })

    # Grouped names by shape class
    by_shape_class = collections.defaultdict(lambda: {"count": 0, "numel": 0, "optimizer": "", "names": []})
    for group_name, p_set, opt in [
        ("NorMuon", set_normuon, "normuon"),
        ("AdamW_other_decay", set_other_decay, "adamw"),
        ("AdamW_no_decay", set_no_decay, "adamw"),
        ("AdamW_engram", set_engram, "adamw"),
    ]:
        for p in p_set:
            shape_str = str(list(p.shape))
            key = f"{opt}:{shape_str}"
            by_shape_class[key]["count"] += 1
            by_shape_class[key]["numel"] += p.numel()
            by_shape_class[key]["optimizer"] = opt
            by_shape_class[key]["shape"] = list(p.shape)
            by_shape_class[key]["names"].append(p_to_name[p])

    return {
        "name": entry["name"],
        "category": entry["category"],
        "source": entry["source"],
        "total_params": total_params,
        "total_bytes_bf16": total_bytes_bf16,
        "normuon": {
            "params": n_normuon,
            "bytes_bf16": n_normuon * 2,
            "fraction": normuon_frac,
            "num_tensors": len(set_normuon),
        },
        "adamw": {
            "total_params": n_adamw_total,
            "total_bytes_bf16": n_adamw_total * 2,
            "fraction": adamw_frac,
            "num_tensors": len(set_other_decay) + len(set_no_decay) + len(set_engram),
            "breakdown": {
                "other_decay_params": n_other_decay,
                "no_decay_params": n_no_decay,
                "engram_params": n_engram,
            },
        },
        "validation": {
            "all_params_assigned": is_complete,
            "dropped_params": dropped_params,
            "overlaps": overlaps,
            "disjoint_check": len(overlaps) == 0,
        },
        "flagged_2d_weights_in_normuon": flagged_2d_weights,
        "flagged_3d_moe_expert_tensors": flagged_3d_moe_experts,
        "shape_classes": dict(by_shape_class),
    }


def main():
    print("Running L18 Group Audit across all candidate architectures on torch.device('meta')...")
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DATA_OUT_DIR / "2026-10-20_l18_group_audit_v1.json"

    results = []
    for entry in ARCH_CONFIGS:
        res = audit_model(entry)
        results.append(res)
        print(f"\n--- {res['name']} ({res['category']}) ---")
        print(f"Total Params: {res['total_params']:,} ({res['total_bytes_bf16'] / (1024*1024):.1f} MB bf16)")
        print(f"  NorMuon (2D decay matrices): {res['normuon']['params']:,} ({res['normuon']['fraction']*100:.1f}%), {res['normuon']['num_tensors']} tensors")
        print(f"  AdamW total:                 {res['adamw']['total_params']:,} ({res['adamw']['fraction']*100:.1f}%), {res['adamw']['num_tensors']} tensors")
        print(f"    - 3D/other decay:          {res['adamw']['breakdown']['other_decay_params']:,}")
        print(f"    - No decay (biases/norms): {res['adamw']['breakdown']['no_decay_params']:,}")
        print(f"    - Engram tables:           {res['adamw']['breakdown']['engram_params']:,}")
        print(f"  Validation: complete={res['validation']['all_params_assigned']}, disjoint={res['validation']['disjoint_check']}")

        if res["flagged_2d_weights_in_normuon"]:
            print(f"  Flagged 2D non-attn/FFN in NorMuon ({len(res['flagged_2d_weights_in_normuon'])} tensors):")
            for item in res["flagged_2d_weights_in_normuon"]:
                print(f"    * {item['name']} shape={item['shape']} ({item['description']})")

        if res["flagged_3d_moe_expert_tensors"]:
            moe_3d_params = sum(t["numel"] for t in res["flagged_3d_moe_expert_tensors"])
            moe_3d_frac = moe_3d_params / res["total_params"]
            print(f"  Flagged 3D MoE expert tensors in AdamW: {moe_3d_params:,} params ({moe_3d_frac*100:.1f}% of total model)")
            for item in res["flagged_3d_moe_expert_tensors"]:
                print(f"    * {item['name']} shape={item['shape']} ({item['numel']:,} params, {item['fraction_of_total_params']*100:.1f}%)")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAudit complete! Saved detailed JSON to {out_json}")


if __name__ == "__main__":
    main()
