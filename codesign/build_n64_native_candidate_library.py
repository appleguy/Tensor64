#!/usr/bin/env python3
"""Build the first machine-readable N64-native architecture candidate library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tensor64_codesign.ids import stable_id
from tensor64_codesign.model_candidate import build_model_candidate_manifest
from tensor64_codesign.model_roofline import build_model_resource_roofline
from tensor64_codesign.synthetic_probe import build_synthetic_probe_plan


STUDY = "docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md"
LIBRARY_VERSION = 1


def _binding() -> dict[str, Any]:
    return {"status": "shape_only", "plan_id": None, "roofline_id": None}


def _operation(
    revision: str,
    role: str,
    invocations: int,
    shape: dict[str, int],
    weights: list[str],
) -> dict[str, Any]:
    return {
        "role": role,
        "semantic_op_id": stable_id("semantic_op", revision, role),
        "invocations_per_token": invocations,
        "plan_binding": _binding(),
        "shape": shape,
        "weight_set_ids": weights,
    }


def _weight(
    weight_set_id: str,
    *,
    total: int,
    load: int,
    policy: str,
    cartridge: int = 0,
    pinned: int = 0,
    reusable: int = 0,
) -> dict[str, Any]:
    return {
        "weight_set_id": weight_set_id,
        "load_policy": policy,
        "total_bytes": total,
        "cartridge_bytes_per_load": load,
        "runtime_residency": {
            "cartridge_bytes": cartridge,
            "rdram_pinned_bytes": pinned,
            "rdram_reusable_bytes": reusable,
        },
    }


def _base(
    *,
    family: str,
    name: str,
    layers: int,
    hidden: int,
    block_groups: list[dict[str, Any]],
    weight_format: str,
    parameter_count: int,
    active_parameters: int,
    reserved_rdram_bytes: int,
    state_tensors: list[dict[str, Any]],
) -> dict[str, Any]:
    model_id = stable_id("model", "tensor64-n64-native-v1", family)
    revision = stable_id(
        "model_revision", model_id, "architecture-study-2026-10-03", LIBRARY_VERSION
    )
    return {
        "model_id": model_id,
        "model_revision_id": revision,
        "name": name,
        "architecture": {
            "family": family,
            "logical_layer_count": layers,
            "hidden_size": hidden,
            "vocabulary_size": 32_768,
            "context_length": 512,
            "block_groups": block_groups,
        },
        "numerics": {
            "weight_bits": 4,
            "activation_bits": 16,
            "accumulator_bits": 32,
            "weight_scale_policy": "row_tile_shared_exponent",
            "weight_group_size": None,
            "weight_format": weight_format,
            "activation_format": "int16_block_floating",
        },
        "memory": {
            "transient_peak_bytes": 524_288,
            "reserved_rdram_bytes": reserved_rdram_bytes,
            "state_tensors": state_tensors,
        },
        "training": {
            "parameter_count": parameter_count,
            "active_parameter_count_per_token": active_parameters,
            "status": "prospective_untrained",
            "tokenizer_id": "falcon-32768-reference-tokenizer",
        },
    }


def f1_spec() -> dict[str, Any]:
    spec = _base(
        family="f1_falcon_derived_student",
        name="F1 Falcon-derived width-512 student",
        layers=12,
        hidden=512,
        block_groups=[
            {
                "name": "parallel-attention-mamba",
                "logical_block_count": 12,
                "unique_parameter_sets": 12,
                "mixer": "parallel_attention_mamba2",
                "ffn_hidden_size": 512,
            }
        ],
        weight_format="row_tile_int4",
        parameter_count=48_315_200,
        active_parameters=31_490_048,
        reserved_rdram_bytes=3_154_714,
        state_tensors=[
            {
                "name": "ssm-state",
                "kind": "recurrent",
                "fixed_bytes": 393_216,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "conv-history",
                "kind": "convolution",
                "fixed_bytes": 41_472,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "kv-cache",
                "kind": "kv_cache",
                "fixed_bytes": 0,
                "bytes_per_position": 3_168,
                "max_positions": 512,
            },
            {
                "name": "state-guard-ledger-reservation",
                "kind": "other",
                "fixed_bytes": 2_048,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
        ],
    )
    revision = spec["model_revision_id"]
    spec["weight_sets"] = [
        _weight("mamba-input", total=3_444_480, load=3_444_480, policy="per_token", cartridge=3_444_480),
        _weight("mamba-output", total=1_597_440, load=1_597_440, policy="per_token", cartridge=1_597_440),
        _weight("attention-qkvo", total=3_993_600, load=3_993_600, policy="per_token", cartridge=3_993_600),
        _weight("ffn", total=4_792_320, load=4_792_320, policy="per_token", cartridge=4_792_320),
        _weight("head-u", total=33_280, load=33_280, policy="per_token", cartridge=33_280),
        _weight("head-v", total=2_228_224, load=2_228_224, policy="sequence_resident", pinned=2_228_224),
        _weight("embedding-table", total=8_912_896, load=272, policy="per_invocation", cartridge=8_912_896),
        _weight("small-parameters", total=95_872, load=95_872, policy="sequence_resident", pinned=95_872),
    ]
    spec["operations"] = [
        _operation(revision, "mamba_input_projection", 12, {"rows": 1104, "columns": 512}, ["mamba-input"]),
        _operation(revision, "mamba_output_projection", 12, {"rows": 512, "columns": 512}, ["mamba-output"]),
        _operation(revision, "attention_qkvo_projection", 12, {"rows": 1280, "columns": 512}, ["attention-qkvo"]),
        _operation(revision, "ffn_projection_bundle", 12, {"matrix_elements": 786432}, ["ffn"]),
        _operation(revision, "head_u_projection", 1, {"rows": 128, "columns": 512}, ["head-u"]),
        _operation(revision, "head_v_projection", 1, {"rows": 32768, "columns": 128}, ["head-v"]),
        _operation(revision, "embedding_lookup", 1, {"rows": 1, "columns": 512}, ["embedding-table"]),
        _operation(revision, "resident_small_parameter_work", 1, {"elements": 47936}, ["small-parameters"]),
        _operation(revision, "mamba_state_update", 12, {"inner": 512, "state": 32}, []),
        _operation(revision, "attention_context", 12, {"positions": 512, "query_heads": 8, "head_dim": 64}, []),
    ]
    return spec


def f2_spec() -> dict[str, Any]:
    spec = _base(
        family="f2_native_dense_recurrent_hybrid",
        name="F2 width-384 diagonal-recurrent hybrid",
        layers=20,
        hidden=384,
        block_groups=[
            {
                "name": "recurrent",
                "logical_block_count": 15,
                "unique_parameter_sets": 15,
                "mixer": "bounded_convex_diagonal_recurrence",
                "ffn_hidden_size": 768,
            },
            {
                "name": "attention",
                "logical_block_count": 5,
                "unique_parameter_sets": 5,
                "mixer": "causal_attention_6q_1kv",
                "ffn_hidden_size": 768,
            },
        ],
        weight_format="row_tile_int4_mixer_head_with_int2_ffn",
        parameter_count=54_044_032,
        active_parameters=41_353_216,
        reserved_rdram_bytes=3_165_850,
        state_tensors=[
            {
                "name": "recurrent-state",
                "kind": "recurrent",
                "fixed_bytes": 23_040,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "conv-history",
                "kind": "convolution",
                "fixed_bytes": 69_120,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "kv-cache",
                "kind": "kv_cache",
                "fixed_bytes": 0,
                "bytes_per_position": 660,
                "max_positions": 512,
            },
            {
                "name": "state-guard-ledger-reservation",
                "kind": "other",
                "fixed_bytes": 2_048,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
        ],
    )
    revision = spec["model_revision_id"]
    spec["weight_sets"] = [
        _weight("recurrent-projections", total=9_008_640, load=9_008_640, policy="per_token", cartridge=9_008_640),
        _weight("attention-projections", total=878_080, load=878_080, policy="per_token", cartridge=878_080),
        _weight("ffn-int2", total=4_577_280, load=4_577_280, policy="per_token", cartridge=4_577_280),
        _weight("head-u", total=25_088, load=25_088, policy="per_token", cartridge=25_088),
        _weight("head-v", total=2_228_224, load=2_228_224, policy="sequence_resident", pinned=2_228_224),
        _weight("embedding-table", total=6_815_744, load=208, policy="per_invocation", cartridge=6_815_744),
        _weight("small-parameters", total=215_808, load=215_808, policy="sequence_resident", pinned=215_808),
    ]
    spec["operations"] = [
        _operation(revision, "recurrent_projection_bundle", 15, {"matrix_elements": 1179648}, ["recurrent-projections"]),
        _operation(revision, "attention_qkvo_projection", 5, {"matrix_elements": 344064}, ["attention-projections"]),
        _operation(revision, "ffn_gate_up_projection", 20, {"rows": 1536, "columns": 384}, ["ffn-int2"]),
        _operation(revision, "ffn_down_projection", 20, {"rows": 384, "columns": 768}, ["ffn-int2"]),
        _operation(revision, "head_u_projection", 1, {"rows": 128, "columns": 384}, ["head-u"]),
        _operation(revision, "head_v_projection", 1, {"rows": 32768, "columns": 128}, ["head-v"]),
        _operation(revision, "embedding_lookup", 1, {"rows": 1, "columns": 384}, ["embedding-table"]),
        _operation(revision, "resident_small_parameter_work", 1, {"elements": 107904}, ["small-parameters"]),
        _operation(revision, "diagonal_recurrent_update", 15, {"expanded_width": 768}, []),
        _operation(revision, "attention_context", 5, {"positions": 512, "query_heads": 6, "head_dim": 64}, []),
    ]
    return spec


def f3_spec() -> dict[str, Any]:
    spec = _base(
        family="f3_sparse_expert_hybrid",
        name="F3 width-384 top-one sparse expert hybrid",
        layers=16,
        hidden=384,
        block_groups=[
            {
                "name": "recurrent",
                "logical_block_count": 12,
                "unique_parameter_sets": 12,
                "mixer": "bounded_convex_diagonal_recurrence",
                "ffn_hidden_size": 256,
            },
            {
                "name": "attention",
                "logical_block_count": 4,
                "unique_parameter_sets": 4,
                "mixer": "causal_attention_6q_1kv",
                "ffn_hidden_size": 256,
            },
        ],
        weight_format="row_tile_int4_shared_plus_top1_routed_experts",
        parameter_count=56_062_336,
        active_parameters=29_237_248,
        reserved_rdram_bytes=3_208_858,
        state_tensors=[
            {
                "name": "recurrent-state",
                "kind": "recurrent",
                "fixed_bytes": 18_432,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "conv-history",
                "kind": "convolution",
                "fixed_bytes": 55_296,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
            {
                "name": "kv-cache",
                "kind": "kv_cache",
                "fixed_bytes": 0,
                "bytes_per_position": 528,
                "max_positions": 512,
            },
            {
                "name": "state-guard-ledger-reservation",
                "kind": "other",
                "fixed_bytes": 2_048,
                "bytes_per_position": 0,
                "max_positions": 512,
            },
        ],
    )
    revision = spec["model_revision_id"]
    spec["weight_sets"] = [
        _weight("recurrent-projections", total=7_206_912, load=7_206_912, policy="per_token", cartridge=7_206_912),
        _weight("attention-projections", total=702_464, load=702_464, policy="per_token", cartridge=702_464),
        _weight("shared-experts", total=2_416_640, load=2_416_640, policy="per_token", cartridge=2_416_640),
        _weight("routed-expert-bank", total=9_666_560, load=2_416_640, policy="per_token", cartridge=9_666_560),
        _weight("head-u", total=25_088, load=25_088, policy="per_token", cartridge=25_088),
        _weight("head-v", total=2_228_224, load=2_228_224, policy="sequence_resident", pinned=2_228_224),
        _weight("embedding-table", total=6_815_744, load=208, policy="per_invocation", cartridge=6_815_744),
        _weight("routers", total=49_152, load=49_152, policy="sequence_resident", pinned=49_152),
        _weight("norm-conv-bias", total=172_800, load=172_800, policy="sequence_resident", pinned=172_800),
    ]
    spec["operations"] = [
        _operation(revision, "recurrent_projection_bundle", 12, {"matrix_elements": 1179648}, ["recurrent-projections"]),
        _operation(revision, "attention_qkvo_projection", 4, {"matrix_elements": 344064}, ["attention-projections"]),
        _operation(revision, "shared_expert_bundle", 16, {"matrix_elements": 294912}, ["shared-experts"]),
        _operation(revision, "selected_routed_expert_bundle", 16, {"matrix_elements": 294912}, ["routed-expert-bank"]),
        _operation(revision, "router_scores", 16, {"rows": 4, "columns": 384}, ["routers"]),
        _operation(revision, "head_u_projection", 1, {"rows": 128, "columns": 384}, ["head-u"]),
        _operation(revision, "head_v_projection", 1, {"rows": 32768, "columns": 128}, ["head-v"]),
        _operation(revision, "embedding_lookup", 1, {"rows": 1, "columns": 384}, ["embedding-table"]),
        _operation(revision, "resident_norm_conv_bias_work", 1, {"elements": 86400}, ["norm-conv-bias"]),
        _operation(revision, "diagonal_recurrent_update", 12, {"expanded_width": 768}, []),
        _operation(revision, "attention_context", 4, {"positions": 512, "query_heads": 6, "head_dim": 64}, []),
    ]
    return spec


CANDIDATES = {
    "f1": {
        "spec": f1_spec,
        "expected_pi_bytes_per_token": 13_861_392,
        "reported_matrix_macs_per_token": 31_490_048,
        "hypothesis": "Lowest recovery risk: retain width 512 and Falcon-derived structure while shrinking depth/state and pinning rank-128 output V.",
        "failure_mode": "Twelve-layer recovery or rank-128 logits may lose too much knowledge despite preserved residual width.",
    },
    "f2": {
        "spec": f2_spec,
        "expected_pi_bytes_per_token": 14_489_296,
        "reported_matrix_macs_per_token": 41_353_216,
        "hypothesis": "Small diagonal recurrent state buys context/RDRAM headroom while a 15R/5A hybrid tests a more N64-native dense architecture.",
        "failure_mode": "INT2 FFNs and tiny diagonal state may damage knowledge, copying, entity binding, or long-form coherence.",
    },
    "f3": {
        "spec": f3_spec,
        "expected_pi_bytes_per_token": 12_767_952,
        "reported_matrix_macs_per_token": 29_237_248,
        "hypothesis": "Top-one routed experts trade cartridge capacity for lower active bytes/MACs while retaining an always-on shared expert.",
        "failure_mode": "Router collapse, quantized score ties, or a need for top-two routing can erase the stream budget.",
    },
}


def build_library(output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for short_name, definition in CANDIDATES.items():
        candidate_dir = output / short_name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        manifest = build_model_candidate_manifest(definition["spec"]())
        roofline = build_model_resource_roofline(manifest, [])
        probe_plan = build_synthetic_probe_plan(manifest)
        expected = definition["expected_pi_bytes_per_token"]
        observed = manifest["derived_accounting"]["steady_state_cartridge_bytes_per_token"]
        if observed != expected:
            raise ValueError(
                f"{short_name}: derived PI bytes/token {observed} != study ledger {expected}"
            )
        (candidate_dir / "candidate.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (candidate_dir / "resource_roofline.json").write_text(
            json.dumps(roofline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (candidate_dir / "synthetic_probe_plan.json").write_text(
            json.dumps(probe_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        rows.append(
            {
                "name": short_name,
                "candidate_id": manifest["candidate_id"],
                "family": manifest["architecture"]["family"],
                "candidate_manifest": f"{short_name}/candidate.json",
                "resource_roofline": f"{short_name}/resource_roofline.json",
                "synthetic_probe_plan": f"{short_name}/synthetic_probe_plan.json",
                "resource_coverage": roofline["coverage"]["status"],
                "steady_state_cartridge_bytes_per_token": observed,
                "reported_matrix_macs_per_token": definition[
                    "reported_matrix_macs_per_token"
                ],
                "hypothesis": definition["hypothesis"],
                "failure_mode": definition["failure_mode"],
            }
        )

    index = {
        "artifact_kind": "tensor64_n64_native_candidate_library",
        "schema_version": 1,
        "library_version": LIBRARY_VERSION,
        "source": STUDY,
        "status": (
            "prospective_untrained; manifest PI/memory accounting is exact to the "
            "source ledgers, while shape-only operation rooflines remain partial "
            "until mappings and physical cost models exist"
        ),
        "candidates": rows,
    }
    (output / "index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    index = build_library(args.output_dir)
    print(json.dumps(index, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
