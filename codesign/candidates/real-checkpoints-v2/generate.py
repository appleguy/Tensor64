#!/usr/bin/env python3
"""Build the v2 checkpoint screening table from v1 plus pinned HF metadata."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V1 = REPO / "codesign/candidates/real-checkpoints-v1/results.json"
G64_NUM, G64_DEN = 9, 16  # 32 code bytes + one 2-B BF16 scale + one 2-B BF16 bias / 64 weights
SHORTLIST = 2048
RDRAM_CAP = 6_000_000
STRICT_RDRAM = 7_597_480
ROM_CAP = 64 * 1024 * 1024 - 128 * 1024
PI_BYTES = 14_757_760
PI_FLOOR_S = 0.758
PHYS_D640_MS = 1118.62

OVERRIDES = {
    "tiiuae/Falcon-H1-Tiny-90M-Instruct": dict(
        config_sha256_fetched="ad03d15093bb70a67db7d0179dea83172d6ec7fd29618e1d65edecd8eeea1563"),
    "apple/OpenELM-270M": dict(hidden_size=1280, layer_count=16, tied=True,
                               family="openelm", intermediate_size=None,
                               geometry_note="per-layer OpenELM widths are nonuniform"),
    "facebook/MobileLLM-125M": dict(parameters=124_600_000, vocabulary_size=32_000,
        hidden_size=576, layer_count=30, intermediate_size=1536, tied=True,
        family="mobilellm", revision="f6820a829b347aaa6674a705c82be3db47b1f9ee",
        parameter_basis="HF model card rounded 124.6M; gated checkpoint has no exposed safetensors count"),
    "facebook/MobileLLM-R1.5-140M": dict(vocabulary_size=128_000, hidden_size=576,
        layer_count=15, intermediate_size=2048, tied=True, family="mobilellm",
        geometry_note="gated config fetch denied; fields from the official model card"),
    "facebook/MobileLLM-R1.5-360M": dict(vocabulary_size=128_000, hidden_size=1024,
        layer_count=15, intermediate_size=4096, tied=True, family="mobilellm",
        geometry_note="gated config fetch denied; fields from the official model card"),
    "google/gemma-3-270m": dict(vocabulary_size=262_144, hidden_size=640,
        layer_count=18, intermediate_size=2048, tied=True, family="gemma3",
        num_attention_heads=4, num_key_value_heads=1, head_dim=256,
        layer_types=["sliding_attention"] * 5 + ["full_attention"] +
                    ["sliding_attention"] * 5 + ["full_attention"] +
                    ["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=512,
        config_sha256_fetched="8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046",
        geometry_note="Pinned HF config: 15 sliding + 3 full-attention layers; Q head dim 256; tie flag omitted and modeled tied from parameter total"),
    "google/gemma-3-270m-it": dict(vocabulary_size=262_144, hidden_size=640,
        layer_count=18, intermediate_size=2048, tied=True, family="gemma3",
        num_attention_heads=4, num_key_value_heads=1, head_dim=256,
        layer_types=["sliding_attention"] * 5 + ["full_attention"] +
                    ["sliding_attention"] * 5 + ["full_attention"] +
                    ["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=512,
        config_sha256_fetched="8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046",
        geometry_note="Pinned HF config: 15 sliding + 3 full-attention layers; Q head dim 256; tie flag omitted and modeled tied from parameter total"),
    "HuggingFaceTB/SmolLM2-135M": dict(intermediate_size=1536, num_attention_heads=9,
        num_key_value_heads=3, head_dim=64, context_length=8192,
        config_sha256_fetched="1d556eab73b69c7f11f64c7c5ea2dbeb71fe674377d0d21a136dfbda935de809"),
    "HuggingFaceTB/SmolLM2-135M-Instruct": dict(intermediate_size=1536, num_attention_heads=9,
        num_key_value_heads=3, head_dim=64, context_length=8192,
        config_sha256_fetched="8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
    "ibm-granite/granite-4.0-350m": dict(intermediate_size=2048, num_attention_heads=16,
        num_key_value_heads=4, head_dim=64, context_length=32768,
        config_sha256_fetched="089690e22b9eafadcdd385afa5b6f3ea2446674ff5398c71df23be059d7c795d"),
    "ibm-granite/granite-4.0-h-350m": dict(intermediate_size=2048, num_attention_heads=12,
        num_key_value_heads=4, head_dim=64, context_length=32768,
        layer_types=["mamba" if i not in (10, 13, 17, 27) else "attention" for i in range(32)],
        ssm_layer_indices=[i for i in range(32) if i not in (10, 13, 17, 27)],
        ssm_inner=1536, ssm_state_size=128, ssm_head_dim=32, ssm_groups=1, conv_width=4,
        config_sha256_fetched="c11be93f2e5f83096042b19c3df3b0d982819b63c5378e0b6a82c4fdbe017fac"),
}

ADDITIONS = [
    dict(model_id="PleIAs/Monad", parameters=56_656_128, vocabulary_size=8192,
        hidden_size=256, layer_count=64, intermediate_size=768, tied=True,
        num_attention_heads=4, num_key_value_heads=4, head_dim=64,
        max_position_embeddings=2048, rope_theta=10000, rms_norm_eps=1e-5,
        family="llama", revision="d8fce6b01ee5c5575bf00a74f6e6463ab5796112",
        source_kind="HF safetensors metadata + pinned config.json",
        config_sha256_fetched="372f08edea825d37672981e5e503208abcc1424e36754eed72e9bb9e281a602e",
        context_length=2048),
    dict(model_id="PleIAs/Baguettotron", parameters=320_956_992, vocabulary_size=65_536,
        hidden_size=576, layer_count=80, intermediate_size=1536, tied=True,
        num_attention_heads=9, num_key_value_heads=3, head_dim=64, context_length=4096,
        family="llama", revision="504b4c11c8a48c168ce3cbae8afa4ed759eb5b25",
        source_kind="HF safetensors metadata + pinned config.json",
        config_sha256_fetched="89f850ff9918363206702675f48efaf66c920599744e0e77e3dff81d9270bfad"),
    dict(model_id="LiquidAI/LFM2-350M", parameters=354_483_968, vocabulary_size=65_536,
        hidden_size=1024, layer_count=16, intermediate_size=None, tied=True,
        num_attention_heads=16, num_key_value_heads=8, context_length=128000,
        full_attention_layer_indices=[2, 5, 8, 10, 12, 14], conv_cache_length=3,
        conv_dim=1024, conv_dim_out=1024, block_ff_dim=6656, block_use_swiglu=True,
        family="lfm2", revision="f37d3f5c8c5484bc01dad379a595cf4c68c4e70e",
        source_kind="HF safetensors metadata + pinned config.json",
        config_sha256_fetched="fd3b3fba4e50e7b9a22bd41cbab59e9b28e319b2de19668d7fd9777c8d1a9ba1",
        geometry_note="10 convolution + 6 full-attention layers; conv cache L=3, block FF dim 6656; tie flag omitted, modeled tied per LFM2 default"),
    dict(model_id="DedeProGames/Wisp-5M-Instruct", parameters=5_115_456,
        vocabulary_size=8192, hidden_size=192, layer_count=9, intermediate_size=512,
        tied=True, family="llama", revision="929cfc118f7dc9259ad39cc2ede7acb5530f44a0",
        num_attention_heads=6, num_key_value_heads=2, head_dim=32, context_length=2048,
        config_sha256_fetched="2d480c1c4dbd5ec578bc6c4c5ea2dbeb71fe674377d0d21a136dfbda935de809",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-24"),
    dict(model_id="DedeProGames/Wisp-15M-Instruct", parameters=15_531_840,
        vocabulary_size=8192, hidden_size=320, layer_count=12, intermediate_size=864,
        tied=True, family="llama", revision="dd3c59fb898f06a656c9502212c108362fcbc37d",
        num_attention_heads=10, num_key_value_heads=2, head_dim=32, context_length=2048,
        config_sha256_fetched="e604ddd38a2def4f974252dd360d723a9bff5f34e1710650f8c58d3b3b75970d",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-24"),
    dict(model_id="MinimaLabs/KLM-1.5", parameters=98_975_308, vocabulary_size=4160,
        hidden_size=512, layer_count=24, intermediate_size=1408, tied=True,
        family="klm", revision="b2bbc22327c2b85316c23e871a91b1287aefa795",
        source_kind="HF search safetensors metadata + pinned config",
        config_sha256_fetched="b656237949276aa56ff7ad6a8902e4037175e52740704d4b02ee839204aa229e",
        created_at="2026-10-22",
        geometry_note="Gated DeltaNet state mixed with attention/KV"),
    dict(model_id="glossia/Rambley-V2.1-64M", parameters=67_397_848,
        vocabulary_size=16_384, hidden_size=384, layer_count=18, intermediate_size=2560,
        tied=True, family="rambley_v2", revision="7eeaef197a37d1db27cd4f4fb6ae88b7d2855264",
        source_kind="HF search safetensors metadata + pinned config",
        config_sha256_fetched="e45f89124872b9b65af408c351ed49dbba6e11a3580116b536073c5cc36f9797",
        created_at="2026-10-21",
        geometry_note="HF tensor metadata count 67.40M; card labels it 64M"),
    dict(model_id="glossia/Rambley-V2.1-350M-Pretrain", parameters=348_583_480,
        vocabulary_size=16_384, hidden_size=896, layer_count=18, intermediate_size=6144,
        tied=True, family="rambley_v2", revision="d5fa7debe97d8d2f834c48375fce1a0d257b986d",
        source_kind="HF search safetensors metadata + pinned config",
        config_sha256_fetched="ed41b3735cbd5d0bb4aa91f359b2011c265c9ae302862b6fcbaad60199272cfa",
        created_at="2026-10-26"),
    dict(model_id="glossia/Rambley-V2.1-350M", parameters=348_583_480,
        vocabulary_size=16_384, hidden_size=896, layer_count=18, intermediate_size=6144,
        tied=True, family="rambley_v2", revision="31fca4bf0b33242a8c33fd2ffc29e0709ede02ac",
        source_kind="HF search safetensors metadata + pinned config",
        config_sha256_fetched="ed41b3735cbd5d0bb4aa91f359b2011c265c9ae302862b6fcbaad60199272cfa",
        created_at="2026-10-27"),
    dict(model_id="FINAL-Bench/VKORE-325M-NPU-Base", parameters=325_624_832,
        vocabulary_size=256, hidden_size=1024, layer_count=20, intermediate_size=3584,
        tied=False, family="llama", revision="c0f79a3368cba5296063aa8e6c0273ae27232671",
        source_kind="HF search safetensors metadata + pinned config",
        config_sha256_fetched="5b3381a583b05da54ffc7e51ce5213ba7aba1cad606a44f5e4be600484dc56a7",
        created_at="2026-10-26",
        geometry_note="byte-level vocab; shortlist includes all 256 outputs and is not output-changing"),
]

CREATED_AFTER_CUTOFF = "2026-10-15"

# Exact uniform dense geometries for which arm_pricing_v1 can emit a partial
# per-layer weight/RSP event DAG. Its SIM-TICK result is a known-work subtotal,
# never a complete-token prediction; unknown attention/KV/output events remain.
TICK_GEOMETRIES = {
    "DedeProGames/Wisp-5M-Instruct": dict(layers=9, hidden=192, ffn=512, vocab=8192,
        context=2048, kv_heads=2, kv_head_dim=32, pi="fast"),
    "DedeProGames/Wisp-15M-Instruct": dict(layers=12, hidden=320, ffn=864, vocab=8192,
        context=2048, kv_heads=2, kv_head_dim=32, pi="fast"),
    "PleIAs/Monad": dict(layers=64, hidden=256, ffn=768, vocab=8192,
        context=2048, kv_heads=4, kv_head_dim=64, pi="fast"),
    "PleIAs/Baguettotron": dict(layers=80, hidden=576, ffn=1536, vocab=65536,
        context=4096, kv_heads=3, kv_head_dim=64, pi="fast"),
    "HuggingFaceTB/SmolLM2-135M": dict(layers=30, hidden=576, ffn=1536, vocab=49152,
        context=8192, kv_heads=3, kv_head_dim=64, pi="fast"),
    "HuggingFaceTB/SmolLM2-135M-Instruct": dict(layers=30, hidden=576, ffn=1536, vocab=49152,
        context=8192, kv_heads=3, kv_head_dim=64, pi="fast"),
    "ibm-granite/granite-4.0-350m": dict(layers=28, hidden=1024, ffn=2048, vocab=100352,
        context=32768, kv_heads=4, kv_head_dim=64, pi="fast"),
    "ibm-granite/granite-4.0-h-350m": dict(layers=32, hidden=768, ffn=2048, vocab=100352,
        context=32768, kv_heads=4, kv_head_dim=64, pi="fast",
        ssm_layers=tuple(i for i in range(32) if i not in (10, 13, 17, 27)),
        ssm_inner=1536, ssm_state_size=128, ssm_head_dim=32, ssm_groups=1, conv_width=4),
}


def ceil_pack(params: int) -> int:
    # Idealized tensor padding is excluded; 9/16 is the v1 convention.
    return (params * G64_NUM + G64_DEN - 1) // G64_DEN


def source_url(model_id: str, revision: str) -> str:
    return f"https://huggingface.co/{model_id}/tree/{revision}"


def runtime_need(m):
    family = m["family"]
    if family == "falcon_h1":
        return "Existing Falcon hybrid runtime (Mamba2 + attention); already console-run"
    if family == "mamba":
        return "New Mamba recurrent-state/scan kernels; state lifecycle and checkpoint lowering"
    if family == "lfm2":
        return "New LFM2 conv-state + attention/KV kernels and layer schedule"
    if family == "granitemoehybrid" and "-h-" in m["model_id"]:
        return "New Mamba + attention/KV kernels; hybrid layer schedule"
    if family == "granitemoehybrid":
        return "New dense attention/GQA kernels; exact Granite head and norm path"
    if family == "gpt_neox":
        return "New GPT-NeoX fused-QKV attention/KV, two-projection GELU MLP and untied output head"
    if family == "openelm":
        return "New dense OpenELM kernels; per-layer nonuniform heads/FFN"
    if family == "mobilellm":
        return "New dense MobileLLM GQA kernels"
    if family == "gemma3":
        return "New Gemma 3 kernels; mixed sliding/full attention and KV"
    if family == "klm":
        return "New Gated DeltaNet state + attention/KV kernels"
    if family == "rambley_v2":
        return "New Rambley gated-GQA kernels, hyperconnection residual and custom architecture lowering"
    if family == "llama":
        if m["model_id"] == "FINAL-Bench/VKORE-325M-NPU-Base":
            return "New Llama attention/FFN/KV kernels plus separate untied output head"
        return "New dense Llama/GQA kernels and KV cache"
    return "New architecture-specific decoder kernels"


def tick_missing(m):
    missing = [
        "attention QK/softmax/value work, KV append/read traffic and cache/RDRAM/SP-DMA schedule; arm_pricing_v1 prices only projection GEMVs",
        "exact embedding lookup, output-head/logits/sampling path, tokenizer and per-tensor INT4 packing/alignment events",
        "CPU normalization/rotary/residual/cache invalidation, stage synchronization and whole-token arbitration schedule",
    ]
    if m["family"] == "mamba":
        missing.append("checkpoint is Mamba-1, while Tick's SSM arm is Mamba-2; Mamba-1 recurrence/state scan, state buffers and scheduling are absent")
    if m["family"] == "falcon_h1":
        missing.append("parallel Mamba2 and attention branches plus branch merge in each Falcon layer; ArmSpec permits one mixer type per layer")
        missing.append("Mamba2 recurrence/scan work, recurrent-state buffers and state-update scheduling")
    if m["family"] == "granitemoehybrid" and "-h-" in m["model_id"]:
        missing.append("Mamba2 selective-scan recurrence/state IO and convolution execution; event plan retains these as UNKNOWN per Mamba layer")
    if m["family"] == "lfm2":
        missing.append("LFM2 depthwise convolution kernels/cache state, exact conv/attention block transitions and KV events")
    if m["family"] == "klm":
        missing.append("Gated DeltaNet recurrence/state buffers and update schedule, distinct from attention KV")
    if m["family"] == "openelm":
        missing.append("per-layer varying query/KV head counts and FFN widths; ArmSpec has one uniform width per model")
    if m["family"] == "gemma3":
        missing.append("15 sliding-window vs 3 full-attention block schedule; Gemma Q head dim 256 exceeds hidden/4 and is not represented by the uniform projection model")
    if m["family"] == "gpt_neox":
        missing.append("GPT-NeoX fused-QKV/bias layout, two-projection GELU MLP (not 3-projection SwiGLU), untied input/output tables")
    if m["family"] == "mobilellm":
        missing.append("pinned gated config remains access-denied; model-card geometry lacks verified projection/layer details for an exact Tick spec")
    if m["family"] == "rambley_v2":
        missing.append("custom conditional attention gate, hyperconnection/multi-stream residual path and custom layer lowering")
    if m["model_id"] == "FINAL-Bench/VKORE-325M-NPU-Base":
        missing.append("separate untied dense input embedding and output head; current ArmSpec only supports tied dense or rank-128 heads")
    return missing


def tick_analysis(m):
    geometry = TICK_GEOMETRIES.get(m["model_id"])
    if geometry is None:
        return {
            "whole_token_label": "FLOOR",
            "sim_tick_run": False,
            "sim_tick": None,
            "reason": "No exact geometry mapping into arm_pricing_v1; no proxy Tick shape substituted.",
            "missing": tick_missing(m),
        }
    sys.path.insert(0, str(REPO))
    from codesign.event_sim.arm_pricing_v1 import ArmSpec, price_arm

    spec = ArmSpec(name=m["model_id"], **geometry)
    result = price_arm(spec)
    event_plan = result["event_plan"]
    unknown = [event for event in event_plan if event["duration_ms"] is None]
    return {
        "whole_token_label": "FLOOR",
        "sim_tick_run": True,
        "sim_tick": {
            "label": "SIM-TICK",
            "known_work_ms": result["known_work_tick_floor"]["value_ms"],
            "known_work_evidence": result["known_work_tick_floor"]["evidence"],
            "known_work_method": result["known_work_tick_floor"]["method"],
            "whole_token_ms": None,
            "whole_token_evidence": result["ms_token"]["evidence"],
            "whole_token_unknown_reason": result["ms_token"]["reason"],
            "pi_profile": "fast, 19,460,000 B/s; separate SIM profile, not today's D640 slope",
            "spec": result["spec"],
            "event_count": len(event_plan),
            "unknown_event_count": len(unknown),
            "unknown_event_kinds": sorted({event["kind"] for event in unknown}),
            "event_plan": event_plan,
        },
        "reason": "Exact uniform projection/FFN geometry priced; attention/KV and other UNKNOWN events prevent a whole-token Tick prediction.",
        "missing": tick_missing(m),
    }


def load_models():
    v1 = json.loads(V1.read_text())
    rows = []
    v1_fields = ("model_id", "parameters", "vocabulary_size", "hidden_size", "layer_count",
                 "family", "revision", "checkpoint_config_sha256",
                 "params_excluding_input_only_embedding", "tie_word_embeddings",
                 "layer_types", "moe", "model_config_available")
    for old in v1["candidates"]:
        if old.get("parameters") and old["parameters"] <= 400_000_000:
            m = {key: old[key] for key in v1_fields if key in old}
            override = OVERRIDES.get(m["model_id"], {})
            m.update(override)
            m.setdefault("family", m.get("family") or "unknown")
            m.setdefault("revision", old.get("revision"))
            if not m.get("parameters"):
                continue
            if m.get("model_id") == "facebook/MobileLLM-125M":
                m["revision"] = override["revision"]
            m["source"] = source_url(m["model_id"], m["revision"])
            m["source_kind"] = override.get("parameter_basis", "v1 pinned safetensors/config metadata")
            rows.append(m)
        elif old.get("model_id") == "facebook/MobileLLM-125M":
            m = {"model_id": old["model_id"]}
            m.update(OVERRIDES[m["model_id"]])
            m["source"] = source_url(m["model_id"], m["revision"])
            m["source_kind"] = m["parameter_basis"]
            rows.append(m)
    for added in ADDITIONS:
        m = dict(added)
        m["model_type"] = m["family"]
        m["source"] = source_url(m["model_id"], m["revision"])
        m["tie_word_embeddings"] = m["tied"]
        rows.append(m)

    for m in rows:
        if "tied" not in m:
            tie_flag = m.get("tie_word_embeddings")
            m["tied"] = None if tie_flag is None else bool(tie_flag)
        if "active_parameters" not in m:
            # V1's active parameter field already removes only input-only embeddings.
            active = m.get("params_excluding_input_only_embedding")
            if isinstance(active, int) and active > 0:
                m["active_parameters"] = active
            elif m["tied"] is True:
                m["active_parameters"] = m["parameters"]
            elif m["tied"] is False:
                m["active_parameters"] = m["parameters"] - m["hidden_size"] * m["vocabulary_size"]
            else:
                raise ValueError(f"missing tied status and v1 active count for {m['model_id']}")
        vocab = m.get("vocabulary_size")
        hidden = m.get("hidden_size")
        if not isinstance(vocab, int) or not isinstance(hidden, int):
            raise ValueError(f"missing vocab/hidden width for {m['model_id']}")
        full = ceil_pack(m["active_parameters"])
        cut_rows = max(0, vocab - SHORTLIST)
        short_params = m["active_parameters"] - cut_rows * hidden
        shortlist = ceil_pack(short_params)
        resident = min(RDRAM_CAP, full)
        m["int4_g64"] = {
            "active_parameters_per_token": m["active_parameters"],
            "full_unembedding_bytes_per_token": full,
            "shortlist_2k_bytes_per_token": shortlist,
            "shortlist_output_changes": vocab > SHORTLIST,
            "shortlist_rows_removed": cut_rows,
            "best_6mb_residency_bytes": resident,
            "best_6mb_streamed_bytes_per_token": full - resident,
            "full_checkpoint_image_bytes": ceil_pack(m["parameters"]),
            "fits_rom_64mib_minus_save_reserve": ceil_pack(m["parameters"]) <= ROM_CAP,
            "pi_floor_seconds": {
                "full_unembedding": full / (PI_BYTES / PI_FLOOR_S),
                "shortlist_2k": shortlist / (PI_BYTES / PI_FLOOR_S),
                "best_6mb_residency": (full - resident) / (PI_BYTES / PI_FLOOR_S),
            },
        }
        m["runtime_work"] = runtime_need(m)
        m["tick"] = tick_analysis(m)
        m["evidence_label"] = "FLOOR"
        m["source"] = m.get("source") or source_url(m["model_id"], m["revision"])
    rows.sort(key=lambda m: (m["int4_g64"]["pi_floor_seconds"]["full_unembedding"], m["model_id"]))
    for rank, m in enumerate(rows, 1):
        m["rank_by_full_unembedding_floor"] = rank
    return rows


def owner_focus_analysis(models):
    """Per-unit transfer floors and independent what-if deltas for Falcon/Monad."""
    by_id = {m["model_id"]: m for m in models}
    falcon = by_id["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
    monad = by_id["PleIAs/Monad"]
    rate = PI_BYTES / PI_FLOOR_S

    def unit(name, count, byte_count):
        return {
            "unit": name,
            "units_per_token": count,
            "bytes_per_unit": byte_count,
            "pi_floor_ms_per_unit": byte_count / rate * 1000,
            "total_bytes_per_token": count * byte_count,
            "total_pi_floor_ms": count * byte_count / rate * 1000,
            "evidence": "FLOOR",
        }

    # Falcon G64 bodies use the pinned execution plan's row padding: 1,696
    # rows for Mamba in-projection, plus 512x768 Mamba out, GQA, and SwiGLU.
    f_geometry = json.loads((REPO / "codesign/candidates/real-checkpoint-plans-v1/falcon-h1-90m.json").read_text())["geometry"]
    f_hidden, f_ffn, f_layers = f_geometry["hidden"], f_geometry["ffn"], f_geometry["layers"]
    f_mamba = ceil_pack((1696 + f_ffn) * f_hidden)
    f_attention = ceil_pack(2 * f_hidden * f_hidden + 2 * f_geometry["kv_heads"] * f_geometry["head_dim"] * f_hidden)
    f_ffn_bytes = ceil_pack(3 * f_hidden * f_ffn)
    f_head = ceil_pack(falcon["vocabulary_size"] * f_hidden)
    f_plan = json.loads((REPO / "codesign/candidates/real-checkpoint-plans-v1/falcon-h1-90m.json").read_text())
    if (f_mamba + f_attention + f_ffn_bytes) * f_layers != f_plan["streaming_schedule"]["body_weight_bytes"]:
        raise AssertionError("Falcon per-layer G64 decomposition differs from pinned execution plan")
    f_other = falcon["int4_g64"]["full_unembedding_bytes_per_token"] - f_head - f_layers * (f_mamba + f_attention + f_ffn_bytes)
    if f_other < 0:
        raise AssertionError("Falcon G64 unit decomposition exceeds full model bytes")
    f_units = [unit("Mamba2 in/out projections", f_layers, f_mamba),
               unit("GQA Q/K/V/O projections", f_layers, f_attention),
               unit("SwiGLU gate/up/down", f_layers, f_ffn_bytes),
               unit("tied full-vocabulary head", 1, f_head),
               unit("norm/scalar and tensor-count residual", 1, f_other)]

    d, f, layers = monad["hidden_size"], monad["intermediate_size"], monad["layer_count"]
    attn_params = 4 * d * d  # 4Q/4KV, head_dim 64, no GQA reduction
    ffn_params = 3 * d * f  # SwiGLU gate/up/down
    norm_params = 2 * d
    m_attention, m_ffn = ceil_pack(attn_params), ceil_pack(ffn_params)
    m_norm, m_final_norm = ceil_pack(norm_params), ceil_pack(d)
    m_head = ceil_pack(monad["vocabulary_size"] * d)
    m_units = [unit("Llama self-attention Q/K/V/O", layers, m_attention),
               unit("SwiGLU gate/up/down", layers, m_ffn),
               unit("two RMSNorm vectors", layers, m_norm),
               unit("final RMSNorm", 1, m_final_norm),
               unit("tied 8K output head", 1, m_head)]
    if sum(x["total_bytes_per_token"] for x in m_units) != monad["int4_g64"]["full_unembedding_bytes_per_token"]:
        raise AssertionError("Monad per-layer G64 decomposition differs from full parameter screen")
    kv_per_position = layers * 2 * monad["num_key_value_heads"] * monad["head_dim"] * 2  # BF16 K and V

    def optimizer_savings(model):
        q = model["int4_g64"]
        full = q["full_unembedding_bytes_per_token"]
        return [
            {"optimization": "6 MB weight residency", "bytes_saved_per_token": full - q["best_6mb_streamed_bytes_per_token"],
             "pi_floor_ms_saved": (full - q["best_6mb_streamed_bytes_per_token"]) / rate * 1000,
             "effect": "PI transfer only; abstract divisible residency; not additive to other rows"},
            {"optimization": "2K-row output shortlist", "bytes_saved_per_token": full - q["shortlist_2k_bytes_per_token"],
             "pi_floor_ms_saved": (full - q["shortlist_2k_bytes_per_token"]) / rate * 1000,
             "output_changes": q["shortlist_output_changes"],
             "effect": "PI transfer only; output support changes; not additive to other rows"},
            {"optimization": "layer fusion", "bytes_saved_per_token": 0, "pi_floor_ms_saved": 0.0,
             "non_pi_ms_saved": None,
             "effect": "does not remove cartridge weights; CPU/RSP/SP-DMA time awaits model-specific SIM-TICK timeline"},
        ]

    monad_kv = {
        "dtype_baseline": "BF16 assumption (2 bytes per K/V element)",
        "bytes_per_context_position": kv_per_position,
        "bytes_at_context_128": kv_per_position * 128,
        "bytes_at_context_2048": kv_per_position * monad["max_position_embeddings"],
        "int8_bytes_at_context_128": kv_per_position * 128 // 2,
        "int8_storage_and_attention_read_bytes_saved_at_context_128": kv_per_position * 128 // 2,
        "max_context_under_strict_rdram_bf16_no_other_allocations": STRICT_RDRAM // kv_per_position,
        "max_context_under_strict_rdram_int8_no_other_allocations": STRICT_RDRAM // (kv_per_position // 2),
        "max_context_with_6mb_weights_bf16_no_other_allocations": (STRICT_RDRAM - RDRAM_CAP) // kv_per_position,
        "max_context_with_6mb_weights_int8_no_other_allocations": (STRICT_RDRAM - RDRAM_CAP) // (kv_per_position // 2),
        "pi_bytes_saved": 0,
        "non_pi_ms_saved": None,
        "effect": "KV is RDRAM/SP-DMA traffic, not cartridge PI; conversion cost and timing require SIM-TICK/runtime measurement",
    }
    return {
        "scope": "Falcon and Monad receive additional source-backed per-unit PI-floor decomposition; checkpoint-specific SIM-TICK known-work plans are recorded separately per supported geometry",
        "pi_rate_bytes_per_second": rate,
        "falcon": {"evidence": "FLOOR", "geometry_source": "pinned v1 falcon-h1-90m execution plan",
                   "unit_timeline": f_units,
                   "full_g64_bytes": falcon["int4_g64"]["full_unembedding_bytes_per_token"],
                   "full_pi_floor_seconds": falcon["int4_g64"]["pi_floor_seconds"]["full_unembedding"],
                   "optimizations": optimizer_savings(falcon)},
        "monad": {"evidence": "FLOOR", "geometry_source": monad["source"], "unit_timeline": m_units,
                  "monad_hidden_size": d, "attention_heads": monad["num_attention_heads"],
                  "key_value_heads": monad["num_key_value_heads"], "head_dim": monad["head_dim"],
                  "full_g64_bytes": monad["int4_g64"]["full_unembedding_bytes_per_token"],
                  "full_pi_floor_seconds": monad["int4_g64"]["pi_floor_seconds"]["full_unembedding"],
                  "kv": monad_kv, "optimizations": optimizer_savings(monad),
                  "host_int4_pack": {"commit": "ea104864", "pack_bytes": 28_665_345,
                                     "bytes_per_token": 28_533_321,
                                     "current_pi_floor_seconds": 28_533_321 / rate,
                                     "fp32_greedy_ids_matching": 13, "generated_tokens": 128,
                                     "first_divergence_token": 4,
                                     "evidence": "FLOOR", "source": "b-sss9z host oracle result; no console/card I/O"}},
        "tick_scope": "Per-unit rows above are PI transfer FLOORs only; separate SIM-TICK known-work event plans exist for the exact geometries in the ranked table. Full non-PI token timelines still require attention/KV, output/CPU and any Mamba state/scan lowering.",
    }


def solve_aggregate_residency(models):
    """Run the placer on an optimistic divisible two-object aggregate split."""
    sys.path.insert(0, str(REPO / "codesign/rdram_placer"))
    from optimize import solve

    for m in models:
        q = m["int4_g64"]
        full_image = q["full_checkpoint_image_bytes"]
        active = q["full_unembedding_bytes_per_token"]
        if full_image > ROM_CAP:
            m["rdram_placer_result"] = {
                "status": "ROM_CAP_EXCEEDED_NOT_SOLVED",
                "evidence_label": "FLOOR",
                "reason": "full idealized checkpoint image exceeds the current ROM image budget",
                "upper_bound_stream_bytes": q["best_6mb_streamed_bytes_per_token"],
            }
            continue
        resident = min(RDRAM_CAP, active)
        objects = [dict(id="resident_active_slice", size_bytes=max(1, resident),
                        alignment_bytes=1, live_phases=["decode"],
                        bytes_per_token=resident, requests_per_token=1,
                        access_evidence="ESTIMATED")]
        remainder_size = full_image - resident
        remainder_bytes = active - resident
        if remainder_size:
            objects.append(dict(id="remainder", size_bytes=remainder_size,
                                alignment_bytes=1, live_phases=["decode"],
                                bytes_per_token=remainder_bytes,
                                requests_per_token=1 if remainder_bytes else 0,
                                access_evidence="ESTIMATED"))
        result = solve({"phases": ["decode"],
                        "capacities": {"rdram": 8_388_608, "cart_rom": ROM_CAP},
                        "rdram_policy_bytes": RDRAM_CAP, "objects": objects})
        streamed = sum(row["bytes"] for row in result["pi_serial_schedule"])
        expected = q["best_6mb_streamed_bytes_per_token"]
        if streamed != expected:
            raise AssertionError(f"placer byte mismatch for {m['model_id']}: {streamed} != {expected}")
        m["rdram_placer_result"] = {
            "status": result["status"],
            "evidence_label": "FLOOR",
            "aggregate_two_object_abstraction": True,
            "policy_bytes": RDRAM_CAP,
            "stream_bytes_per_token": streamed,
            "placement_tiers": {row["id"]: row["tier"] for row in result["placements"]},
            "qualification": "aggregate divisible-weight abstraction; serial PI only, not a deployable layout",
        }


def table_rows(models):
    lines = []
    for m in models:
        q = m["int4_g64"]
        sim = m["tick"]["sim_tick"]
        sim_cell = (f"{sim['known_work_ms']:.3f} ms (SIM-TICK, partial)"
                    if sim else "— (FLOOR only)")
        link = f"[{m['model_id']}]({m['source']})"
        rom = "fits*" if q["fits_rom_64mib_minus_save_reserve"] else "over 64MiB"
        lines.append(
            f"| {m['rank_by_full_unembedding_floor']} | {link} | {m['parameters']/1e6:.1f}M | {m['vocabulary_size']:,} | "
            f"{q['full_unembedding_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['full_unembedding']:.3f} | "
            f"{q['shortlist_2k_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['shortlist_2k']:.3f} | "
            f"{q['best_6mb_streamed_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['best_6mb_residency']:.3f} | "
            f"{rom} | FLOOR | {sim_cell} | {m['runtime_work']} |"
        )
    return "\n".join(lines)


def deep_report(focus):
    lines = [
        "## Falcon and Monad per-unit floor detail",
        "These are per-unit PI transfer-floor decompositions for Falcon and Monad. The ranked table separately includes SIM-TICK known-work event plans for every exact geometry exposed by arm_pricing_v1.",
        "### Per-unit cartridge-transfer timeline (`FLOOR`, not `SIM-TICK`)",
        "Each unit's seconds are bytes divided by today's measured D640 raw-PI slope. These are transfer floors only; they are not CPU/RSP/SP-DMA schedules or wall-time predictions.",
        "| Model | Unit per decode | Count | G64 B/unit | PI floor ms/unit | Total MB/token | Total PI floor ms | Label |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, model in (("Falcon-H1-Tiny-90M", focus["falcon"]), ("PleIAs/Monad", focus["monad"])):
        for row in model["unit_timeline"]:
            lines.append(
                f"| {name} | {row['unit']} | {row['units_per_token']} | {row['bytes_per_unit']:,} | "
                f"{row['pi_floor_ms_per_unit']:.3f} | {row['total_bytes_per_token']/1e6:.3f} | "
                f"{row['total_pi_floor_ms']:.3f} | FLOOR |"
            )
        lines.append(
            f"| {name} | **whole weight stream** | 1 | {model['full_g64_bytes']:,} | "
            f"{model['full_pi_floor_seconds']*1000:.3f} | {model['full_g64_bytes']/1e6:.3f} | "
            f"{model['full_pi_floor_seconds']*1000:.3f} | FLOOR |"
        )
    monad = focus["monad"]
    kv = monad["kv"]
    lines.extend([
        "",
        "Falcon's Oct 15 execution plan lists 1,688 true Mamba in-projection rows padded to 1,696 for the packed execution layout; this decomposition follows the plan's padded transfer bytes, not an unpadded tensor count.",
        f"Monad host INT4 oracle pack is {monad['host_int4_pack']['pack_bytes']:,} B and streams {monad['host_int4_pack']['bytes_per_token']:,} B/token (commit `{monad['host_int4_pack']['commit']}`), giving a separate current-path `FLOOR` of {monad['host_int4_pack']['current_pi_floor_seconds']:.3f} s/token; this is not the hypothetical affine G64 row above and is not `MEASURED-PHYS`. Host fixed-point INT4 greedy IDs match FP32 on {monad['host_int4_pack']['fp32_greedy_ids_matching']}/{monad['host_int4_pack']['generated_tokens']} tokens; first divergence is generated token {monad['host_int4_pack']['first_divergence_token']} (host-only quality warning, not console evidence).",
        f"Monad pinned geometry is d={monad['monad_hidden_size']}, 64 layers, 4Q/4KV heads × d64. BF16 KV costs {kv['bytes_per_context_position']:,} B/context position ({kv['bytes_at_context_128']:,} B at ctx128, exactly the full 8 MiB before code/weights and above the strict 7,597,480 B policy); INT8 halves it to {kv['int8_bytes_at_context_128']:,} B at ctx128, which still cannot coexist with a 6,000,000 B weight pin. Ignoring all other allocations, strict-RDRAM maxima are ctx{kv['max_context_under_strict_rdram_bf16_no_other_allocations']} BF16 or ctx{kv['max_context_under_strict_rdram_int8_no_other_allocations']} INT8, and only ctx{kv['max_context_with_6mb_weights_bf16_no_other_allocations']} / ctx{kv['max_context_with_6mb_weights_int8_no_other_allocations']} with 6 MB weights. KV reads use RDRAM/SP-DMA, not PI.",
        "### Ranked independent optimization deltas (PI-floor savings only)",
        "These are independent what-ifs against full G64 transfer, not additive and not wall-time savings. Non-PI fusion/KV savings are intentionally withheld until the checkpoint-aware `SIM-TICK` per-unit timeline exists.",
        "| Model | Rank by known PI-floor saving | Weight bytes avoided/token | PI floor ms saved | Effect / caveat | Label |",
        "|---|---|---:|---:|---|---|",
    ])
    for name, model in (("Falcon-H1-Tiny-90M", focus["falcon"]), ("PleIAs/Monad", focus["monad"])):
        opts = sorted(model["optimizations"], key=lambda x: -x["pi_floor_ms_saved"])
        for rank, opt in enumerate(opts, 1):
            lines.append(
                f"| {name} | {rank}. {opt['optimization']} | {opt['bytes_saved_per_token']:,} | "
                f"{opt['pi_floor_ms_saved']:.3f} | {opt['effect']} | FLOOR |"
            )
        if name == "PleIAs/Monad":
            lines.append(
                f"| {name} | {len(opts)+1}. BF16→INT8 KV at ctx128 | {kv['int8_storage_and_attention_read_bytes_saved_at_context_128']:,} RDRAM B | "
                f"0.000 PI ms | halves KV storage/read bytes; non-PI ms saved requires Tick's RDRAM/SP-DMA timeline | FLOOR |"
            )
    lines.extend([
        "",
        "Fusion removes no cartridge weights, so its PI-floor saving is exactly 0 ms; any CPU/RSP/SP-DMA speedup needs a complete model event plan. Likewise KV compression changes RDRAM cache traffic/capacity, not PI bytes. The opt-in `arm_pricing_v1` SIM-TICK plans price known weight/RSP work only; unknown attention/KV, CPU, and state events prevent whole-token timing.",
    ])
    return "\n".join(lines) + "\n\n"


def render(models):
    pi_rate = PI_BYTES / PI_FLOOR_S
    old_falcon_bytes, old_falcon_rate, old_falcon_measured = 49_800_000, 5_230_000, 10.0
    old_pred = old_falcon_bytes / old_falcon_rate
    old_bytes_current_pred = old_falcon_bytes / pi_rate
    falcon = next(m for m in models if m["model_id"] == "tiiuae/Falcon-H1-Tiny-90M-Instruct")
    current_g64_pred = falcon["int4_g64"]["full_unembedding_bytes_per_token"] / pi_rate
    error = old_pred - old_falcon_measured
    focus = owner_focus_analysis(models)
    v2 = {
        "schema": "tensor64.real-checkpoints-v2",
        "derived_from": ["codesign/candidates/real-checkpoints-v1/results.json",
                         "codesign/candidates/real-checkpoint-plans-v1 (Oct 15)"],
        "method": {
            "g64_pack_bytes_per_parameter": "9/16 (36 bytes per 64 values: 32 INT4 codes + one 2-byte BF16 scale + one 2-byte BF16 bias)",
            "active_parameter_rule": "v1 params_excluding_input_only_embedding when available; otherwise total params, except untied models subtract the input-only d_model*vocab table",
            "per_token_scope": "all active decoder weights plus the full output projection; one-row input-embedding lookups, padding/alignment, tokenizer, biases outside source params, CPU/RSP, KV/state and quantization quality are excluded",
            "shortlist": "output projection rows capped at 2048; changes logits/support and does not imply token-quality equivalence; unchanged one-row embedding lookup is excluded",
            "rdram": "optimistic divisible active-weight upper bound: place min(active G64 bytes, 6,000,000) bytes resident and stream the remainder; this is not a deployed layout or measured residency",
            "decimal_MB": True,
            "pi_rate_bytes_per_second": pi_rate,
            "pi_rate_derivation": "14,757,760 B / 0.758 s from today's D640 ROM; historical PI rate excluded",
            "tick": "SIM-TICK known-work event plans use opt-in arm_pricing_v1 only for exact uniform Llama and Granite geometries; all unknown attention/KV, CPU, output and Mamba-state events remain UNKNOWN. Full-token scenario values remain FLOOR.",
        },
        "physical_anchor": {
            "evidence": "MEASURED-PHYS",
            "rom_sha256": "f2a408f269aa6362f2775768fc87ce4f29b59da7d504b173585d99f057b2bf32",
            "bead": "b-ecz.3",
            "bytes_per_token": PI_BYTES,
            "raw_pi_floor_ms": 758,
            "measured_wall_ms_per_token": PHYS_D640_MS,
            "sources": ["codesign/binding_chain_750/ecz3_bytes/CENSUS.md",
                        "owner-provided current b-ecz.3 measured wall time (1118.62 ms/token)"],
        },
        "held_out_falcon": {
            "evidence_input": "MEASURED-PHYS",
            "bytes_per_token_approx": old_falcon_bytes,
            "old_pi_bytes_per_second": old_falcon_rate,
            "measured_seconds_per_token_approx": old_falcon_measured,
            "old_path_prediction_label": "FLOOR",
            "old_path_floor_seconds": old_pred,
            "old_path_error_seconds_vs_10s_approx": error,
            "old_path_error_fraction_vs_10s_approx": error / old_falcon_measured,
            "current_pi_floor_label": "FLOOR",
            "current_pi_bytes_per_second": pi_rate,
            "old_bytes_on_current_path_floor_seconds": old_bytes_current_pred,
            "current_g64_bytes_per_token": falcon["int4_g64"]["full_unembedding_bytes_per_token"],
            "current_g64_path_floor_seconds": current_g64_pred,
            "source": "docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12",
        },
        "owner_selected_deep_dive": focus,
        "hf_search": {
            "cli": "hf models ls --pipeline-tag text-generation --sort created_at; targeted --search queries for Wisp, KLM-1.5, Rambley-V2.1, VKORE-325M, Tinctura",
            "token_source": "~/.cache/huggingface/token (secret not recorded)",
            "date_checked": "2026-11-17",
            "post_cutoff_candidates_included": [m["model_id"] for m in models if m.get("created_at", "") > CREATED_AFTER_CUTOFF],
            "screened_out_pre_cutoff": [
                {"model_id": "bench-labs/tinctura-v1", "created_at": "2026-09-23", "reason": "HF Hub createdAt precedes cutoff"},
                {"model_id": "GODELEV/Rose-1.5-Medium", "created_at": "2026-09-09", "reason": "HF Hub createdAt precedes cutoff"},
            ],
            "latest_cli_search": "hf models ls --num-parameters max:400M --pipeline-tag text-generation --sort created_at --limit 100; plus targeted tiny/350M/small queries",
            "latest_search_filter_note": "Nov 17 newest records had missing configs or implausible 2-69 parameter claims; excluded because no verifiable published causal-LM checkpoint geometry/parameter count was exposed.",
            "scope_note": "Targeted HF CLI model search, not an exhaustive census of every Hub repository; included post-cutoff candidates have pinned causal-LM configs and <=400M published/safetensors parameter counts.",
        },
        "rdram_placer": {
            "policy": "6,000,000 B model-weight what-if within strict 7,597,480 B RDRAM policy",
            "evidence": "FLOOR",
            "layout_status": "NOT_DEPLOYABLE; the placer README says no model-weight residency optimizer is implemented or measured",
            "assumption": "Treat active G64 weight stream as arbitrarily divisible, which is a best-case upper bound and not a tensor-level layout result",
            "solver_run": "MILP run on two aggregate objects (resident active slice + remaining checkpoint image) for image-fit rows; confirms only the divisible upper bound, not placement of actual model tensors.",
            "rom_capacity_note": f"Full-image INT4 estimate checked against {ROM_CAP} B (64 MiB minus 128 KiB reserve); rows above it cannot fit current cartridge-image budget without a different layout/quantization/storage design.",
        },
        "candidates": models,
    }
    d640 = (
        "# Real checkpoints v2: small published LLMs on N64\n\n"
        "**Status:** all per-token scenario seconds are `FLOOR`; selected exact-geometry rows also carry partial `SIM-TICK` known-work event lower bounds, never full-token points. Physical anchors are separated as `MEASURED-PHYS`.\n\n"
        "## Ranked INT4 G64 screen\n\n"
        "Ranked by full-unembedding PI floor (low to high). MB is decimal and values are `MB/token / floor seconds`; "
        "all scenario seconds in a row are `FLOOR`, not whole-token latency; the SIM column is only the documented known-work subtotal. `fits*` is an idealized full checkpoint image "
        "under the N64 64 MiB minus 128 KiB save reserve, before file/layout overhead.\n\n"
        "| # | Pinned checkpoint | Params | Vocab | Full unembedding MB / FLOOR s | 2K-row shortlist MB / FLOOR s | 6MB resident: streamed MB / FLOOR s | INT4 image | Scenario label | SIM-TICK known-work only | Runtime work still needed |\n"
        "|---:|---|---:|---:|---:|---:|---:|---|---|---|---|\n" + table_rows(models) + "\n\n"
        "## Method and physical anchors\n\n"
        "The v1 candidate inventory and Oct 15 plans are the baseline; v1 files are untouched. "
        "Hypothetical affine G64 INT4 uses 36 bytes per 64 parameters (9/16 B/parameter); tensor padding is not modeled. "
        "Per-token active weights use v1's `params_excluding_input_only_embedding` where present; otherwise untied input-only "
        "embeddings are removed, while tied input/output tables count once as the full unembedding. A one-row input embedding "
        "lookup is excluded. Scenario b retains at most 2,048 output rows and is output-changing whenever vocab >2,048; VKORE's "
        "256-row vocabulary is unchanged.\n\n"
        f"Current PI slope: {PI_BYTES:,} B / 0.758 s = {pi_rate/1e6:.6f} decimal MB/s. Today's D640 `MEASURED-PHYS` "
        f"anchor is {PI_BYTES:,} B/token, raw PI floor 758 ms, measured {PHYS_D640_MS:.2f} ms/token, ROM `f2a408f2…`, "
        "b-ecz.3. The 1118.62 ms wall number is the current owner-supplied measurement; the floor is not wall time. "
        "Bytes and ROM identity are cross-linked in `codesign/binding_chain_750/ecz3_bytes/CENSUS.md`.\n\n"
        "The 6,000,000 B residency scenario is a best-case divisible-weight ceiling under the 7,597,480 B strict RDRAM "
        "policy. The `rdram_placer` MILP was run with two aggregate objects for rows whose full idealized image fits the "
        "cartridge budget; it returns the subtractive byte ceiling but is not a tensor-level layout. The placer explicitly "
        "has no model-weight residency implementation or measurement. For the 5M Wisp model the entire packed weight stream "
        "fits in that cap, so the remaining PI bytes are zero. Full-image rows over the 64 MiB ROM budget are "
        "transfer screens only, not present cartridge-fit candidates.\n\n"
        "### Tick boundary\n\n"
        "The README's opt-in `price_arm(ArmSpec(...))` API was run for Wisp-5M, Wisp-15M, Monad, Baguettotron, both SmolLM2-135M variants, Granite-4-350M and Granite-4-H-350M. Each SIM-TICK value schedules exact uniform weight/RSP known-work via the event DAG; it is not a complete token prediction. Dense attention/KV score/value and cache events remain UNKNOWN. Granite-H also retains UNKNOWN Mamba2 convolution, recurrence/state IO on every Mamba layer. Every candidate therefore keeps only the PI `FLOOR` for full-token scenarios. Other unsupported cases name the exact missing architecture operations in `results.json`; no proxy Tick shapes are substituted. The SIM event profile uses `fast` PI at 19.460 MB/s, separately from today's D640 slope 19.469340 MB/s.\n\n"
        "### Held-out Falcon-H1-Tiny-90M check\n\n"
        f"`MEASURED-PHYS` old configuration: ~49.8 MB/token at 5.23 MB/s PI and ~10 s/token. The PI-only `FLOOR` predicts "
        f"{old_pred:.3f} s/token; error {error:+.3f} s ({error/old_falcon_measured:+.2%} vs approximate 10 s). On today's D640 PI "
        f"slope ({pi_rate/1e6:.6f} MB/s), the same old 49.8 MB configuration has a `FLOOR` of {old_bytes_current_pred:.3f} s/token; today's full Falcon G64 screen is {falcon['int4_g64']['full_unembedding_bytes_per_token']/1e6:.3f} MB and {current_g64_pred:.3f} s/token `FLOOR`. No new Falcon run or whole-token timing is claimed. Physical source: `docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12`.\n\n"
        + deep_report(focus)
        + "HF CLI searches used the local token without recording it; only configs and metadata were fetched, never weights. "
        "The selected post-cutoff additions are listed in results.json with exact revisions and Hub creation dates. Tinctura-v1 "
        "and Rose-1.5-Medium were found but excluded because Hub `createdAt` predates 2026-10-15. MobileLLM-125M and "
        "MobileLLM-R1.5 gated config fetches returned access denied; geometry/parameter/vocab values use official model cards. "
        "`MobileLLM-125M` has no "
        "Hub safetensors count, so its published rounded 124.6M parameter count is marked in results.json.\n\n"
        "## Close alternatives\n\n"
        "**PleIAs/Monad** (56.7M, 8K vocab, 31.87 MB full stream) is analyzed in detail but trails Wisp on known-work and layer count; its 64 layers and BF16 KV/RDRAM budget make it a less direct fit. **EleutherAI/pythia-70m** (6 layers, 39.28 MB active stream, 53.77 MB idealized image) has a compact dense GPT-NeoX geometry but needs an untied two-projection GELU runtime.\n\n"
        "## Three best direct-run candidates\n\n"
        "1. **tiiuae/Falcon-H1-Tiny-90M-Instruct** — only candidate here with an existing Falcon hybrid runtime and a physical console run; prioritize runtime/profile work, not new dense kernels. Its old ~10 s/token is measured, not the current-floor prediction.\n"
        "2. **DedeProGames/Wisp-5M-Instruct** — 5.12M params, 8K vocab, 2.88 MB full INT4 G64; its full stream fits the 6 MB residency cap and SIM-TICK known-work is 107.804 ms. New dense Llama/GQA, KV and output kernels are still required; short context or KV compression is needed to share strict RDRAM with buffers.\n"
        "3. **DedeProGames/Wisp-15M-Instruct** — 15.53M params, 8K vocab, 8.74 MB full stream; 6 MB residency reduces the per-token PI stream to 2.74 MB and its SIM-TICK known-work is 364.522 ms. New dense Llama/GQA and KV kernels remain; context must be bounded for RDRAM. Monad is the next alternative (56.7M, 64 layers, 1.436 s SIM-TICK known-work before its missing attention/KV work).\n"
    )
    return v2, d640


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated outputs without writing")
    args = parser.parse_args()
    models = load_models()
    solve_aggregate_residency(models)
    v2, report = render(models)
    outputs = {HERE / "results.json": json.dumps(v2, indent=2, sort_keys=True) + "\n",
               HERE / "REPORT.md": report}
    mismatch = []
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text() != content:
                mismatch.append(path.name)
        else:
            path.write_text(content)
    if mismatch:
        raise SystemExit("generated files differ: " + ", ".join(mismatch))
    if args.check:
        print("PASS: generated v2 report and results are current")
    else:
        print(f"wrote {len(outputs)} files; {len(models)} candidates")


if __name__ == "__main__":
    main()
