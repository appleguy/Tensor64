#!/usr/bin/env python3
"""Measure per-row weight-only INT8/INT4 retention on frozen MLX checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from model import MiniatureLM, model_config
from train import evaluate, file_sha256, get_data


VARIANTS = ("dense_gqa", "shortconv_periodic_gqa")
SEEDS = (42, 43, 44)
TRAINING_TOKENS = 10_000_384


def quantize_per_row(parameters: list[tuple[str, mx.array]], bits: int):
    """Quantize every rank-2 tensor by output row, leaving norm vectors FP32."""
    if bits not in (4, 8):
        raise ValueError("only signed INT4 and INT8 are supported")
    qmax = 7 if bits == 4 else 127
    low = -qmax
    high = qmax
    quantized = []
    row_count = 0
    weight_count = 0
    packed_weight_bytes = 0
    zero_rows = 0
    clipped_values = 0
    scale_min = math.inf
    scale_max = 0.0
    unquantized_elements = 0
    unquantized_tensors = 0

    for name, value in parameters:
        mx.eval(value)
        host = np.asarray(value, dtype=np.float32)
        if host.ndim < 2:
            quantized.append((name, value))
            unquantized_elements += int(host.size)
            unquantized_tensors += 1
            continue

        rows = host.reshape(host.shape[0], -1)
        maxima = np.max(np.abs(rows), axis=1)
        scales = np.where(maxima > 0.0, maxima / qmax, 1.0).astype(np.float32)
        scaled = rows / scales[:, None]
        rounded = np.rint(scaled)  # IEEE ties-to-even, matching the reference contract.
        clipped_values += int(np.count_nonzero((rounded < low) | (rounded > high)))
        codes = np.clip(rounded, low, high).astype(np.int8)
        dequantized = (codes.astype(np.float32) * scales[:, None]).reshape(host.shape)
        quantized.append((name, mx.array(dequantized)))

        row_count += int(rows.shape[0])
        weight_count += int(host.size)
        packed_weight_bytes += int(rows.shape[0]) * ((int(rows.shape[1]) * bits + 7) // 8)
        zero_rows += int(np.count_nonzero(maxima == 0.0))
        scale_min = min(scale_min, float(scales.min()))
        scale_max = max(scale_max, float(scales.max()))

    stats = {
        "quantized_tensors": sum(1 for _, value in parameters if len(value.shape) >= 2),
        "quantized_weight_elements": weight_count,
        "quantized_rows": row_count,
        "zero_rows_using_scale_one": zero_rows,
        "clipped_values_before_saturation": clipped_values,
        "scale_min": scale_min if row_count else None,
        "scale_max": scale_max if row_count else None,
        "packed_weight_bytes_with_per_row_byte_alignment": packed_weight_bytes,
        "fp32_scale_bytes": row_count * 4,
        "fp32_unquantized_tensors": unquantized_tensors,
        "fp32_unquantized_elements": unquantized_elements,
        "fp32_unquantized_bytes": unquantized_elements * 4,
        "estimated_model_payload_bytes": packed_weight_bytes + row_count * 4 + unquantized_elements * 4,
        "packing_assumption": "each quantized row is byte-aligned; INT4 odd-width rows round up to the next byte",
    }
    return quantized, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--eval-batch-windows", type=int, default=16)
    args = parser.parse_args()
    if args.eval_batch_windows < 1:
        raise ValueError("evaluation batch size must be positive")

    split = "valid" if args.split == "validation" else "test"
    data_dir = args.data_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    result_path = run_root / f"quant-results-{args.split}.json"
    if result_path.exists():
        raise FileExistsError(f"quantization results already exist: {result_path}")

    all_results = []
    manifest_hashes = set()
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = run_root / variant / f"seed-{seed:04d}" / f"tokens-{TRAINING_TOKENS}"
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["variant"] != variant or summary["seed"] != seed:
                raise ValueError(f"run identity mismatch in {summary_path}")
            if summary["steps"] != 4883 or summary["training_tokens"] != TRAINING_TOKENS:
                raise ValueError(f"run is not a frozen full-budget checkpoint: {summary_path}")

            checkpoint = run_dir / "model.safetensors"
            checkpoint_hash = file_sha256(checkpoint)
            if checkpoint_hash != summary["checkpoint_sha256"]:
                raise ValueError(f"checkpoint hash differs from summary: {checkpoint}")

            vocab = int(summary["model"]["vocab_size"])
            context = int(summary["context"])
            manifest_path = data_dir / f"wikitext103-manifest-{vocab}.json"
            manifest_hash = file_sha256(manifest_path)
            manifest_hashes.add(manifest_hash)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["tokenizer_sha256"] != summary["tokenizer_sha256"]:
                raise ValueError("checkpoint and data manifest use different tokenizers")
            tokens, token_bytes = get_data(data_dir, vocab, split, manifest)

            mx.random.seed(seed)
            model = MiniatureLM(model_config(variant, vocab, context))
            model.load_weights(str(checkpoint), strict=True)
            mx.eval(model.parameters())
            fp32_parameters = tree_flatten(model.parameters())
            fp32_metrics = evaluate(
                model,
                tokens,
                token_bytes,
                context,
                args.eval_batch_windows,
            )

            formats = {}
            for bits, label in ((8, "int8"), (4, "int4")):
                quantized_parameters, storage = quantize_per_row(fp32_parameters, bits)
                model.load_weights(quantized_parameters, strict=True)
                mx.eval(model.parameters())
                metrics = evaluate(
                    model,
                    tokens,
                    token_bytes,
                    context,
                    args.eval_batch_windows,
                )
                formats[label] = {
                    "bits": bits,
                    "quantization": {
                        "rounding": "nearest, ties-to-even",
                        "symmetric": True,
                        "scale": "max_abs / qmax per output row; scale 1 for all-zero rows",
                        "code_range": [-(7 if bits == 4 else 127), 7 if bits == 4 else 127],
                        "compute": "dequantized weights and activations remain FP32 in MLX; weight-only quality measurement",
                        **storage,
                    },
                    "metrics": metrics,
                    "loss_delta_from_fp32_nats_per_token": (
                        metrics["loss_nats_per_token"] - fp32_metrics["loss_nats_per_token"]
                    ),
                    "bpb_delta_from_fp32": (
                        metrics["bits_per_utf8_byte"] - fp32_metrics["bits_per_utf8_byte"]
                    ),
                }

            result = {
                "variant": variant,
                "seed": seed,
                "split": args.split,
                "checkpoint_sha256": checkpoint_hash,
                "data_manifest_sha256": manifest_hash,
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "fp32": fp32_metrics,
                "formats": formats,
            }
            all_results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    if len(manifest_hashes) != 1:
        raise ValueError("the six checkpoints were not evaluated against one data manifest")
    output = {
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "data_manifest_sha256": next(iter(manifest_hashes)),
        "scope": "weight-only quantization, dequantized FP32 computation; not a N64 latency or bit-exact inference result",
        "results": all_results,
    }
    result_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote quantization results to {result_path}", flush=True)


if __name__ == "__main__":
    main()
