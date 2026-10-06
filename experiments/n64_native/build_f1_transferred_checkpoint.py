#!/usr/bin/env python3
"""Build a deterministic topology-faithful F1 init from pinned Falcon-H1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from f1_model import F1LM, parameter_count
from f1_transfer import (
    F1TransferPlan,
    SOURCE_EMBEDDING_MULTIPLIER,
    SOURCE_LM_HEAD_MULTIPLIER,
    SOURCE_REVISION,
    TARGET_TO_SOURCE_LAYERS,
    source_conv_channels,
    source_mamba_projection_rows,
    transfer_spec,
)


EXPECTED_PARAMETER_COUNT = 48_315_200


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _materialize(x: mx.array) -> mx.array:
    mx.eval(x)
    return x


def _f32(x: mx.array) -> mx.array:
    return _materialize(x.astype(mx.float32))


def _take(x: mx.array, indices: mx.array, *, axis: int) -> mx.array:
    return _materialize(mx.take(x, indices, axis=axis))


def apply_transfer(model: F1LM, source: dict[str, mx.array]) -> None:
    plan = F1TransferPlan()
    plan.validate()
    rows = mx.array(source_mamba_projection_rows(plan), dtype=mx.int32)
    conv_channels = mx.array(source_conv_channels(plan), dtype=mx.int32)

    raw_embedding = _f32(source["model.embed_tokens.weight"])
    embedding = _materialize(raw_embedding * SOURCE_EMBEDDING_MULTIPLIER)
    model.embedding.weight = embedding

    for target_layer, source_layer in enumerate(TARGET_TO_SOURCE_LAYERS):
        t = model.layers[target_layer]
        prefix = f"model.layers.{source_layer}."

        t.operator_norm.weight = _f32(source[prefix + "input_layernorm.weight"])
        t.ffn_norm.weight = _f32(source[prefix + "pre_ff_layernorm.weight"])

        t.attention.q_proj.weight = _f32(source[prefix + "self_attn.q_proj.weight"])
        t.attention.k_proj.weight = _f32(source[prefix + "self_attn.k_proj.weight"])
        t.attention.v_proj.weight = _f32(source[prefix + "self_attn.v_proj.weight"])
        t.attention.out_proj.weight = _f32(source[prefix + "self_attn.o_proj.weight"])

        t.mamba.in_proj.weight = _take(
            _f32(source[prefix + "mamba.in_proj.weight"]), rows, axis=0
        )
        conv = _materialize(
            _f32(source[prefix + "mamba.conv1d.weight"])[:, 0, :]
        )
        t.mamba.conv_kernel = _take(conv, conv_channels, axis=0)
        t.mamba.conv_bias = _take(
            _f32(source[prefix + "mamba.conv1d.bias"]), conv_channels, axis=0
        )
        t.mamba.a_log = _materialize(
            _f32(source[prefix + "mamba.A_log"])[:16]
        )
        t.mamba.d = _materialize(_f32(source[prefix + "mamba.D"])[:16])
        t.mamba.dt_bias = _materialize(
            _f32(source[prefix + "mamba.dt_bias"])[:16]
        )
        t.mamba.out_proj.weight = _materialize(
            _f32(source[prefix + "mamba.out_proj.weight"])[:, :512]
        )

        t.feed_forward.gate.weight = _materialize(
            _f32(source[prefix + "feed_forward.gate_proj.weight"])[:512, :]
        )
        t.feed_forward.up.weight = _materialize(
            _f32(source[prefix + "feed_forward.up_proj.weight"])[:512, :]
        )
        t.feed_forward.down.weight = _materialize(
            _f32(source[prefix + "feed_forward.down_proj.weight"])[:, :512]
        )

    model.final_norm.weight = _f32(source["model.final_layernorm.weight"])

    # Deterministic low-rank approximation of Falcon's effective tied output.
    effective_output = _materialize(raw_embedding * SOURCE_LM_HEAD_MULTIPLIER)
    u, s, vt = mx.linalg.svd(effective_output, compute_uv=True, stream=mx.cpu)
    mx.eval(u, s, vt)
    root_s = _materialize(mx.sqrt(s[:128]))
    model.head_v.weight = _materialize(u[:, :128] * root_s[None, :])
    model.head_u.weight = _materialize(root_s[:, None] * vt[:128, :])


def parameter_statistics(model: F1LM) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name, value in tree_flatten(model.parameters()):
        arr = np.asarray(value, dtype=np.float32)
        result[name] = {
            "shape": list(arr.shape),
            "sum_f64": float(arr.astype(np.float64).sum()),
            "l2_f64": float(np.linalg.norm(arr.astype(np.float64).ravel())),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return result


def validate_source_config(config: dict[str, object]) -> None:
    expected = {
        "vocab_size": 32768,
        "hidden_size": 512,
        "num_hidden_layers": 24,
        "intermediate_size": 768,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "mamba_d_ssm": 768,
        "mamba_n_heads": 24,
        "mamba_d_head": 32,
        "mamba_d_state": 64,
        "mamba_d_conv": 4,
        "embedding_multiplier": SOURCE_EMBEDDING_MULTIPLIER,
        "lm_head_multiplier": SOURCE_LM_HEAD_MULTIPLIER,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"source config {key}={config.get(key)!r}, expected {value!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_weights = source_dir / "model.safetensors"
    source_config = source_dir / "config.json"
    if not source_weights.is_file() or not source_config.is_file():
        raise FileNotFoundError("source snapshot requires model.safetensors and config.json")

    config = json.loads(source_config.read_text(encoding="utf-8"))
    validate_source_config(config)
    source = mx.load(str(source_weights))

    mx.random.seed(0)
    model = F1LM()
    apply_transfer(model, source)
    if parameter_count(model) != EXPECTED_PARAMETER_COUNT:
        raise ValueError("transferred F1 parameter count mismatch")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.safetensors"
    model.save_weights(str(checkpoint))

    repo_root = Path(__file__).resolve().parents[2]
    spec_path = repo_root / "codesign/candidates/n64-native-v1/f1/transfer_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec != transfer_spec():
        raise ValueError("committed F1 transfer spec differs from executable contract")

    manifest = {
        "artifact_kind": "tensor64_f1_transferred_checkpoint",
        "schema_version": 1,
        "source": {
            "repo": spec["source"]["repo"],
            "revision": SOURCE_REVISION,
            "model_sha256": sha256_file(source_weights),
            "config_sha256": sha256_file(source_config),
        },
        "transfer_spec_sha256": sha256_file(spec_path),
        "candidate_id": json.loads(
            (
                repo_root / "codesign/candidates/n64-native-v1/f1/candidate.json"
            ).read_text(encoding="utf-8")
        )["candidate_id"],
        "parameter_count": parameter_count(model),
        "checkpoint_sha256": sha256_file(checkpoint),
        "numeric_fidelity": "topology_float",
        "quality_join_eligible": False,
        "parameter_statistics": parameter_statistics(model),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "parameter_count": manifest["parameter_count"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "source_model_sha256": manifest["source"]["model_sha256"],
        "quality_join_eligible": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
