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
        geometry_note="15 sliding-attention and 3 full-attention blocks; tied embeddings inferred from the parameter total"),
    "google/gemma-3-270m-it": dict(vocabulary_size=262_144, hidden_size=640,
        layer_count=18, intermediate_size=2048, tied=True, family="gemma3",
        geometry_note="15 sliding-attention and 3 full-attention blocks; tied embeddings inferred from the parameter total"),
}

ADDITIONS = [
    dict(model_id="PleIAs/Monad", parameters=56_656_128, vocabulary_size=8192,
        hidden_size=256, layer_count=64, intermediate_size=768, tied=True,
        family="llama", revision="d8fce6b01ee5c5575bf00a74f6e6463ab5796112",
        source_kind="HF safetensors metadata + config.json"),
    dict(model_id="PleIAs/Baguettotron", parameters=320_956_992, vocabulary_size=65_536,
        hidden_size=576, layer_count=80, intermediate_size=1536, tied=True,
        family="llama", revision="504b4c11c8a48c168ce3cbae8afa4ed759eb5b25",
        source_kind="HF safetensors metadata + config.json"),
    dict(model_id="LiquidAI/LFM2-350M", parameters=354_483_968, vocabulary_size=65_536,
        hidden_size=1024, layer_count=16, intermediate_size=None, tied=True,
        family="lfm2", revision="f37d3f5c8c5484bc01dad379a595cf4c68c4e70e",
        source_kind="HF safetensors metadata + config.json; LFM2 tie_embedding defaults true",
        geometry_note="16-layer conv/attention stack"),
    dict(model_id="DedeProGames/Wisp-5M-Instruct", parameters=5_115_456,
        vocabulary_size=8192, hidden_size=192, layer_count=9, intermediate_size=512,
        tied=True, family="llama", revision="929cfc118f7dc9259ad39cc2ede7acb5530f44a0",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-24"),
    dict(model_id="DedeProGames/Wisp-15M-Instruct", parameters=15_531_840,
        vocabulary_size=8192, hidden_size=320, layer_count=12, intermediate_size=864,
        tied=True, family="llama", revision="dd3c59fb898f06a656c9502212c108362fcbc37d",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-24"),
    dict(model_id="MinimaLabs/KLM-1.5", parameters=98_975_308, vocabulary_size=4160,
        hidden_size=512, layer_count=24, intermediate_size=1408, tied=True,
        family="klm", revision="b2bbc22327c2b85316c23e871a91b1287aefa795",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-22",
        geometry_note="Gated DeltaNet state mixed with attention/KV"),
    dict(model_id="glossia/Rambley-V2.1-64M", parameters=67_397_848,
        vocabulary_size=16_384, hidden_size=384, layer_count=18, intermediate_size=2560,
        tied=True, family="rambley_v2", revision="7eeaef197a37d1db27cd4f4fb6ae88b7d2855264",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-21",
        geometry_note="HF tensor metadata count 67.40M; card labels it 64M"),
    dict(model_id="glossia/Rambley-V2.1-350M-Pretrain", parameters=348_583_480,
        vocabulary_size=16_384, hidden_size=896, layer_count=18, intermediate_size=6144,
        tied=True, family="rambley_v2", revision="d5fa7debe97d8d2f834c48375fce1a0d257b986d",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-26"),
    dict(model_id="glossia/Rambley-V2.1-350M", parameters=348_583_480,
        vocabulary_size=16_384, hidden_size=896, layer_count=18, intermediate_size=6144,
        tied=True, family="rambley_v2", revision="31fca4bf0b33242a8c33fd2ffc29e0709ede02ac",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-27"),
    dict(model_id="FINAL-Bench/VKORE-325M-NPU-Base", parameters=325_624_832,
        vocabulary_size=256, hidden_size=1024, layer_count=20, intermediate_size=3584,
        tied=False, family="llama", revision="c0f79a3368cba5296063aa8e6c0273ae27232671",
        source_kind="HF search safetensors metadata + pinned config", created_at="2026-10-26",
        geometry_note="byte-level vocab; shortlist includes all 256 outputs and is not output-changing"),
]

CREATED_AFTER_CUTOFF = "2026-10-15"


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
        return "New dense GPT-NeoX attention/KV kernels"
    if family == "openelm":
        return "New dense OpenELM kernels; per-layer nonuniform heads/FFN"
    if family == "mobilellm":
        return "New dense MobileLLM GQA kernels"
    if family == "gemma3":
        return "New Gemma 3 kernels; mixed sliding/full attention and KV"
    if family == "klm":
        return "New Gated DeltaNet state + attention/KV kernels"
    if family == "rambley_v2":
        return "New Rambley GQA kernels and custom architecture lowering"
    if family == "llama":
        return "New dense Llama/GQA kernels and KV cache"
    return "New architecture-specific decoder kernels"


def tick_missing(m):
    missing = ["checkpoint-to-Tick lowering; exact attention/KV event and cache model",
               "exact embedding, unembedding, tokenizer/head and per-tensor layout events"]
    if m["family"] in ("mamba", "falcon_h1") or (m["family"] == "granitemoehybrid" and "-h-" in m["model_id"]):
        missing.append("Mamba2 recurrence/scan work, recurrent-state buffers and state-update scheduling")
    if m["family"] == "lfm2":
        missing.append("LFM2 convolution cache/state and conv-to-attention block transitions")
    if m["family"] == "klm":
        missing.append("Gated DeltaNet recurrent state/update path in addition to attention/KV")
    if m["family"] == "openelm":
        missing.append("per-layer varying attention heads and FFN widths")
    if m["family"] == "gemma3":
        missing.append("sliding-window versus full-attention KV/event split")
    return missing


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
        m["tick"] = {"label": "FLOOR", "sim_tick_run": False,
                     "reason": "No exact published-checkpoint geometry is expressible by the current synthetic Tick front door.",
                     "missing": tick_missing(m)}
        m["evidence_label"] = "FLOOR"
        m["source"] = m.get("source") or source_url(m["model_id"], m["revision"])
    rows.sort(key=lambda m: (m["int4_g64"]["pi_floor_seconds"]["full_unembedding"], m["model_id"]))
    for rank, m in enumerate(rows, 1):
        m["rank_by_full_unembedding_floor"] = rank
    return rows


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
        link = f"[{m['model_id']}]({m['source']})"
        rom = "fits*" if q["fits_rom_64mib_minus_save_reserve"] else "over 64MiB"
        lines.append(
            f"| {m['rank_by_full_unembedding_floor']} | {link} | {m['parameters']/1e6:.1f}M | {m['vocabulary_size']:,} | "
            f"{q['full_unembedding_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['full_unembedding']:.3f} | "
            f"{q['shortlist_2k_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['shortlist_2k']:.3f} | "
            f"{q['best_6mb_streamed_bytes_per_token']/1e6:.2f} / {q['pi_floor_seconds']['best_6mb_residency']:.3f} | "
            f"{rom} | FLOOR | {m['runtime_work']} |"
        )
    return "\n".join(lines)


def render(models):
    pi_rate = PI_BYTES / PI_FLOOR_S
    old_falcon_bytes, old_falcon_rate, old_falcon_measured = 49_800_000, 5_230_000, 10.0
    old_pred = old_falcon_bytes / old_falcon_rate
    current_pred = old_falcon_bytes / pi_rate
    error = old_pred - old_falcon_measured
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
            "tick": "No exact checkpoint mapping into current Tick CLI's synthetic groups/layers/loops/FFN shape; no proxy Tick times were substituted.",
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
            "current_path_floor_seconds": current_pred,
            "source": "docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12",
        },
        "hf_search": {
            "cli": "hf models ls --pipeline-tag text-generation --sort created_at; targeted --search queries for Wisp, KLM-1.5, Rambley-V2.1, VKORE-325M, Tinctura",
            "token_source": "~/.cache/huggingface/token (secret not recorded)",
            "date_checked": "2026-11-16",
            "post_cutoff_candidates_included": [m["model_id"] for m in models if m.get("created_at", "") > CREATED_AFTER_CUTOFF],
            "screened_out_pre_cutoff": [
                {"model_id": "bench-labs/tinctura-v1", "created_at": "2026-09-23", "reason": "HF Hub createdAt precedes cutoff"},
                {"model_id": "GODELEV/Rose-1.5-Medium", "created_at": "2026-09-09", "reason": "HF Hub createdAt precedes cutoff"},
            ],
            "scope_note": "Targeted current-Hub search, not an exhaustive census of every Hub repository; only causal-LM candidates with <=400M reported parameters were added.",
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
        "**Status:** analytical transfer floors only; no published-checkpoint Tick point is supported. "
        "All model rows are `FLOOR`; physical anchors are separated as `MEASURED-PHYS`.\n\n"
        "## Ranked INT4 G64 screen\n\n"
        "Ranked by full-unembedding PI floor (low to high). MB is decimal and values are `MB/token / floor seconds`; "
        "all three forecasts in a row are `FLOOR`, not whole-token latency. `fits*` is an idealized full checkpoint image "
        "under the N64 64 MiB minus 128 KiB save reserve, before file/layout overhead.\n\n"
        "| # | Pinned checkpoint | Params | Vocab | Full unembedding MB / s | 2K-row shortlist MB / s | 6MB resident: streamed MB / s | INT4 image | Evidence | Runtime work still needed |\n"
        "|---:|---|---:|---:|---:|---:|---:|---|---|---|\n" + table_rows(models) + "\n\n"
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
        "Tick's front door takes synthetic groups/layers-per-group/loops/FFN shapes, not checkpoint configs. It does not "
        "lower exact attention/KV work, checkpoint embeddings/head/tokenizer, or per-tensor packing. Mamba/Falcon/Granite-H "
        "add missing recurrent-state/scan events; LFM2 adds convolution cache/state and conv/attention transitions; KLM adds "
        "Gated DeltaNet state updates; Gemma adds sliding/full-attention distinctions; OpenELM has per-layer varying head/FFN "
        "widths. No whole-checkpoint geometry is expressible, so no proxy `SIM-TICK` runs are passed off as model predictions.\n\n"
        "### Held-out Falcon-H1-Tiny-90M check\n\n"
        f"`MEASURED-PHYS` old configuration: ~49.8 MB/token at 5.23 MB/s PI and ~10 s/token. The PI-only `FLOOR` predicts "
        f"{old_pred:.3f} s/token; error {error:+.3f} s ({error/old_falcon_measured:+.2%} vs approximate 10 s). On today's D640 PI "
        f"slope ({pi_rate/1e6:.6f} MB/s), the same ~49.8 MB/token predicts a `FLOOR` of {current_pred:.3f} s/token. This does not "
        "claim a new Falcon run or whole-token runtime. Physical source: `docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md:12`.\n\n"
        "HF CLI searches used the local token without recording it; only configs and metadata were fetched, never weights. "
        "The selected post-cutoff additions are listed in results.json with exact revisions and Hub creation dates. Tinctura-v1 "
        "and Rose-1.5-Medium were found but excluded because Hub `createdAt` predates 2026-10-15. MobileLLM-125M and "
        "MobileLLM-R1.5 gated config fetches returned access denied; geometry/parameter/vocab values use official model cards. "
        "`MobileLLM-125M` has no "
        "Hub safetensors count, so its published rounded 124.6M parameter count is marked in results.json.\n\n"
        "## Close alternative\n\n"
        "**EleutherAI/pythia-70m** (6 layers, 39.28 MB active stream, 53.77 MB idealized image) has a compact dense GPT-NeoX geometry but needs new kernels. None is end-to-end validated by Tick; only Falcon has an existing physical runtime precedent.\n\n"
        "## Three best direct-run candidates\n\n"
        "1. **tiiuae/Falcon-H1-Tiny-90M-Instruct** — only candidate here with an existing Falcon hybrid runtime and a physical console run; prioritize runtime/profile work, not new dense kernels. Its old ~10 s/token is measured, not the current-floor prediction.\n"
        "2. **DedeProGames/Wisp-5M-Instruct** — smallest selected post-cutoff config-verified candidate (5.12M params, 8K vocab, 2.88 MB full INT4 G64); fits the idealized cartridge and 6 MB resident caps, but needs new dense Llama kernels and has no Tensor64 quality/runtime validation.\n"
        "3. **PleIAs/Monad** — 56.7M params, 8K vocab, 31.87 MB full stream, idealized image fits the 64 MiB reserve; new dense Llama kernels plus attention/KV are needed, and 64 layers make scheduling the risk.\n"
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
