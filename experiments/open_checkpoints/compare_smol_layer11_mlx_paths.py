#!/usr/bin/env python3
"""Compare pinned MLX-LM layer 11 on the saved N64 and host-chain inputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import sys
import types
from pathlib import Path

import numpy as np


MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CHECKPOINT_SHA256 = "01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4"
PROMPT_LENGTH = 37
HIDDEN_SIZE = 576
LAYER_INDEX = 11


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_broken_optional_sklearn() -> None:
    """Avoid loading unused sklearn; the current SciPy wheel fails on this OS."""
    sklearn = types.ModuleType("sklearn")
    sklearn.__spec__ = importlib.machinery.ModuleSpec("sklearn", loader=None)
    metrics = types.ModuleType("sklearn.metrics")
    metrics.__spec__ = importlib.machinery.ModuleSpec("sklearn.metrics", loader=None)
    metrics.roc_curve = lambda *args, **kwargs: None
    sklearn.metrics = metrics
    sys.modules["sklearn"] = sklearn
    sys.modules["sklearn.metrics"] = metrics


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    absolute = np.abs(difference)
    max_index = np.unravel_index(int(np.argmax(absolute)), absolute.shape)
    return {
        "max_abs": float(absolute[max_index]),
        "max_abs_coordinate": [int(x) for x in max_index],
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "over_0p01": int(np.count_nonzero(absolute > 0.01)),
        "target_position_max_abs": float(np.max(absolute[-1])),
        "finite": bool(np.isfinite(actual).all()),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    evaluation_dir = root / "eval_outputs/open_checkpoints/evaluations" / (
        "smollm2-135m-instruct-" + MODEL_REVISION + "/n64-layer-probe"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root
        / ("eval_outputs/open_checkpoints/smollm2-135m-instruct-" + MODEL_REVISION)
        / "mlx-int4-group64/model.safetensors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=evaluation_dir / "smol-layer11-mlx-path-diagnostic.json",
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError(f"checkpoint SHA mismatch: {checkpoint_hash}")

    mask_broken_optional_sklearn()
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.utils import load_model

    mx.set_default_device(mx.gpu)
    model, _config = load_model(checkpoint.parent, lazy=False)

    layer = model.model.layers[LAYER_INDEX]
    cases = {
        "n64_layer10_input": {
            "input": evaluation_dir / "smol-layer10-output-from-n64-f32.bin",
            "host": evaluation_dir / "smol-layer11-output-host-from-n64-f32.bin",
            "n64": evaluation_dir / "smol-layer11-output-from-n64-f32.bin",
        },
        "hostchain_layer10_input": {
            "input": evaluation_dir / "smol-layer10-output-host-from-hostchain-f32.bin",
            "host": evaluation_dir / "smol-layer11-output-host-from-hostchain-f32.bin",
            "n64": None,
        },
    }
    results = {}
    mlx_outputs: dict[str, np.ndarray] = {}
    for name, paths in cases.items():
        input_path = paths["input"]
        inputs = np.fromfile(input_path, dtype="<f4")
        if inputs.size != PROMPT_LENGTH * HIDDEN_SIZE or not np.isfinite(inputs).all():
            raise ValueError(f"invalid activation matrix: {input_path}")
        inputs = inputs.reshape(1, PROMPT_LENGTH, HIDDEN_SIZE)
        output = layer(mx.array(inputs, dtype=mx.float32), mask="causal")
        output = output.astype(mx.float32)
        mx.eval(output)
        actual = np.asarray(output[0], dtype=np.float32).copy()
        del output

        output_path = evaluation_dir / f"smol-layer11-mlx-output-{name}-f32.bin"
        actual.astype("<f4", copy=False).tofile(output_path)
        mlx_outputs[name] = actual

        host = np.fromfile(paths["host"], dtype="<f4").reshape(PROMPT_LENGTH, HIDDEN_SIZE)
        case = {
            "input_path": str(input_path),
            "input_sha256": sha256(input_path),
            "mlx_output": {
                "p0_c507": float(actual[0, 507]),
                "max_abs_value": float(np.max(np.abs(actual))),
                "finite": bool(np.isfinite(actual).all()),
                "sha256_f32": hashlib.sha256(actual.astype("<f4").tobytes()).hexdigest(),
                "path": str(output_path),
            },
            "mlx_vs_host_same_input": metrics(actual, host),
        }
        if paths["n64"] is not None:
            n64_path = paths["n64"]
            n64 = np.fromfile(n64_path, dtype="<f4").reshape(PROMPT_LENGTH, HIDDEN_SIZE)
            case["mlx_vs_n64_output"] = metrics(actual, n64)
            case["n64_output_path"] = str(n64_path)
            case["n64_output_sha256"] = sha256(n64_path)
        results[name] = case
        mx.clear_cache()

    n64_case = cases["n64_layer10_input"]
    hostchain_case = cases["hostchain_layer10_input"]
    host_n64 = np.fromfile(n64_case["host"], dtype="<f4").reshape(PROMPT_LENGTH, HIDDEN_SIZE)
    host_hostchain = np.fromfile(hostchain_case["host"], dtype="<f4").reshape(PROMPT_LENGTH, HIDDEN_SIZE)
    results["input_path_comparison"] = {
        "mlx_n64_input_vs_mlx_hostchain_input": metrics(
            mlx_outputs["n64_layer10_input"], mlx_outputs["hostchain_layer10_input"]
        ),
        "host_n64_input_vs_hostchain_input": metrics(host_n64, host_hostchain),
        "mlx_signed_difference_p0_c507": float(
            mlx_outputs["n64_layer10_input"][0, 507]
            - mlx_outputs["hostchain_layer10_input"][0, 507]
        ),
        "host_signed_difference_p0_c507": float(host_n64[0, 507] - host_hostchain[0, 507]),
    }

    result = {
        "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model_revision": MODEL_REVISION,
        "quantized_checkpoint_sha256": checkpoint_hash,
        "mlx_version": mx.__version__,
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "layer_index": LAYER_INDEX,
        "prompt": "In 1945 Japan",
        "prompt_length": PROMPT_LENGTH,
        "reference_path": "official pinned MLX-LM affine groupwise INT4 checkpoint",
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), **result}, indent=2))


if __name__ == "__main__":
    main()
