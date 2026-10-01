#!/usr/bin/env python3
"""Export frozen miniature SwiGLU weights and validation activations for N64.

The binary format is big-endian for scalar metadata and FP32 values. INT4 uses
two's-complement nibbles, even column in the low nibble. Each layer stores its
INT4 block and traces followed by its INT8 block and traces, allowing the ROM
to stage and measure one weight format at a time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import mlx.core as mx
import numpy as np

from model import MiniatureLM, model_config
from train import file_sha256, get_data


VARIANTS = ("dense_gqa", "shortconv_periodic_gqa")
SEEDS = (42, 43, 44)
TRAINING_TOKENS = 10_000_384
TRACE_POSITIONS = (31, 63, 95, 127)
MAGIC = b"T64MTRC1"


def quantize_rows(weight: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, dict]:
    qmax = 7 if bits == 4 else 127
    rows = np.asarray(weight, dtype=np.float32).reshape(weight.shape[0], -1)
    maxima = np.max(np.abs(rows), axis=1)
    scales = np.where(maxima > 0, maxima / np.float32(qmax), 1.0).astype(np.float32)
    scaled = rows / scales[:, None]
    rounded = np.rint(scaled)
    clipped = int(np.count_nonzero((rounded < -qmax) | (rounded > qmax)))
    ties = int(np.count_nonzero(np.abs(scaled) - np.floor(np.abs(scaled)) == 0.5))
    codes = np.clip(rounded, -qmax, qmax).astype(np.int8).reshape(weight.shape)
    return codes, scales, {
        "bits": bits,
        "rows": int(rows.shape[0]),
        "columns": int(rows.shape[1]),
        "zero_rows": int(np.count_nonzero(maxima == 0)),
        "ties_to_even_cases": ties,
        "clipped_before_saturation": clipped,
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
    }


def pack_int4(codes: np.ndarray) -> bytes:
    flat = np.asarray(codes, dtype=np.int8).reshape(-1)
    if flat.size % 2:
        raise ValueError("INT4 matrix must have an even number of elements")
    nibbles = flat.view(np.uint8) & 0x0F
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return packed.tobytes()


def be_u32(value: int) -> bytes:
    return struct.pack(">I", int(value))


def be_f32(values: np.ndarray) -> bytes:
    return np.asarray(values, dtype=">f4").tobytes(order="C")


def activation_quantize(x: np.ndarray) -> tuple[np.ndarray, np.float32, int]:
    x = np.asarray(x, dtype=np.float32)
    max_abs = np.max(np.abs(x))
    scale = np.float32(max_abs / np.float32(127.0)) if max_abs > 0 else np.float32(1.0)
    scaled = x / scale
    rounded = np.rint(scaled)
    ties = int(np.count_nonzero(np.abs(scaled) - np.floor(np.abs(scaled)) == 0.5))
    codes = np.clip(rounded, -127, 127).astype(np.int8)
    return codes, scale, ties


def quantized_swiglu_reference(
    matrices: dict[str, tuple[np.ndarray, np.ndarray]],
    x_codes: np.ndarray,
    x_scale: np.float32,
) -> tuple[np.ndarray, dict]:
    dots: dict[str, np.ndarray] = {}
    outputs: dict[str, np.ndarray] = {}
    for name in ("gate", "up"):
        codes, scales = matrices[name]
        dots[name] = codes.astype(np.int32) @ x_codes.astype(np.int32)
        dot_f32 = dots[name].astype(np.float32)
        scaled_dot = dot_f32 * scales
        outputs[name] = scaled_dot * x_scale

    gate = outputs["gate"]
    up = outputs["up"]
    sigmoid = np.float32(1.0) / (
        np.float32(1.0) + np.exp(-gate, dtype=np.float32)
    )
    activated = gate * sigmoid
    product = activated * up
    max_abs = np.max(np.abs(product))
    hidden_scale = (
        np.float32(max_abs / np.float32(127.0))
        if max_abs > 0 else np.float32(1.0)
    )
    hidden_scaled = product / hidden_scale
    hidden_rounded = np.rint(hidden_scaled)
    hidden_ties = int(np.count_nonzero(
        np.abs(hidden_scaled) - np.floor(np.abs(hidden_scaled)) == 0.5
    ))
    hidden_codes = np.clip(hidden_rounded, -127, 127).astype(np.int8)

    down_codes, down_scales = matrices["down"]
    down_dot = down_codes.astype(np.int32) @ hidden_codes.astype(np.int32)
    down_f32 = down_dot.astype(np.float32)
    down_scaled = down_f32 * down_scales
    block_output = down_scaled * hidden_scale
    return block_output.astype(np.float32), {
        "intermediate_scale": float(hidden_scale),
        "intermediate_max_abs": float(max_abs),
        "intermediate_ties_to_even_cases": hidden_ties,
        "intermediate_clipped_before_saturation": int(np.count_nonzero(
            (hidden_rounded < -127) | (hidden_rounded > 127)
        )),
        "intermediate_zero": bool(max_abs == 0),
    }


def mlx_array_f32(value: mx.array) -> np.ndarray:
    mx.eval(value)
    return np.asarray(value, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=4,
        help="evenly spaced full validation contexts to sample")
    args = parser.parse_args()
    if args.blocks < 1:
        raise ValueError("--blocks must be positive")

    data_dir = args.data_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"trace output already exists: {output_path}")

    vocab = 8192
    manifest_path = data_dir / f"wikitext103-manifest-{vocab}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = file_sha256(manifest_path)
    tokenizer_hash = manifest["tokenizer_sha256"]
    tokens, _ = get_data(data_dir, vocab, "valid", manifest)
    context = 128
    full_blocks = (len(tokens) - context - 1) // context + 1
    block_ids = np.linspace(0, full_blocks - 1, num=min(args.blocks, full_blocks), dtype=np.int64)
    block_ids = np.unique(block_ids)
    if len(block_ids) != min(args.blocks, full_blocks):
        raise RuntimeError("could not select distinct full validation windows")

    checkpoint_records = []
    quantization_totals = {
        "int4_ties_to_even_cases": 0,
        "int4_clipped_before_saturation": 0,
        "int8_ties_to_even_cases": 0,
        "int8_clipped_before_saturation": 0,
        "input_activation_ties_to_even_cases": 0,
        "int4_intermediate_ties_to_even_cases": 0,
        "int8_intermediate_ties_to_even_cases": 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output:
        output.write(MAGIC)
        for value in (1, 128, 256, 6, len(VARIANTS) * len(SEEDS), len(block_ids) * len(TRACE_POSITIONS)):
            output.write(be_u32(value))
        output.write(bytes.fromhex(manifest_hash))
        output.write(bytes.fromhex(tokenizer_hash))

        for variant_id, variant in enumerate(VARIANTS):
            for seed in SEEDS:
                run_dir = (
                    run_root / variant / f"seed-{seed:04d}"
                    / f"tokens-{TRAINING_TOKENS}"
                )
                summary_path = run_dir / "summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if (summary["variant"], summary["seed"], summary["steps"], summary["training_tokens"]) != (
                    variant, seed, 4883, TRAINING_TOKENS
                ):
                    raise ValueError(f"checkpoint identity/budget mismatch: {summary_path}")
                checkpoint = run_dir / "model.safetensors"
                checkpoint_hash = file_sha256(checkpoint)
                if checkpoint_hash != summary["checkpoint_sha256"]:
                    raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
                if summary["data_manifest_sha256"] != manifest_hash:
                    raise ValueError(f"checkpoint/data manifest mismatch: {checkpoint}")
                mx.random.seed(seed)
                model = MiniatureLM(model_config(variant, vocab, context))
                model.load_weights(str(checkpoint), strict=True)
                mx.eval(model.parameters())

                output.write(be_u32(variant_id))
                output.write(be_u32(seed))
                output.write(bytes.fromhex(checkpoint_hash))
                layer_summaries = []
                captures_by_layer: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
                    [] for _ in model.layers
                ]

                for block_id in block_ids.tolist():
                    input_start = int(block_id) * context
                    input_ids = np.asarray(tokens[input_start:input_start + context], dtype=np.int32)
                    if input_ids.shape != (context,):
                        raise ValueError(f"selected block {block_id} is not full context")
                    mlx_ids = mx.array(input_ids[None, :])
                    expected_logits = model(mlx_ids)
                    x = model.embedding(mlx_ids)
                    layer_captures = []
                    for layer_index, layer in enumerate(model.layers):
                        residual = x + layer.mixer(layer.operator_norm(x))
                        ffn_input = layer.ffn_norm(residual)
                        ffn_output = layer.feed_forward(ffn_input)
                        layer_captures.append((
                            mlx_array_f32(ffn_input)[0],
                            mlx_array_f32(ffn_output)[0],
                        ))
                        x = residual + ffn_output
                    manual_logits = model.embedding.as_linear(model.final_norm(x))
                    mx.eval(expected_logits, manual_logits)
                    max_logits_error = float(mx.max(mx.abs(expected_logits - manual_logits)).item())
                    if max_logits_error > 1.0e-6:
                        raise RuntimeError(
                            f"manual trace pass changed model logits: max error {max_logits_error}"
                        )
                    for layer_index, captured in enumerate(layer_captures):
                        captures_by_layer[layer_index].append((
                            int(block_id), captured[0], captured[1]
                        ))

                for layer_index, layer in enumerate(model.layers):
                    ffn = layer.feed_forward
                    weights = {
                        "gate": mlx_array_f32(ffn.gate.weight),
                        "up": mlx_array_f32(ffn.up.weight),
                        "down": mlx_array_f32(ffn.down.weight),
                    }
                    quantized: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
                    stats: dict[str, dict] = {}
                    for bits in (4, 8):
                        quantized[bits] = {}
                        for name, weight in weights.items():
                            codes, scales, quant_stats = quantize_rows(weight, bits)
                            quantized[bits][name] = (codes, scales)
                            stats[f"{name}_int{bits}"] = quant_stats
                            quantization_totals[f"int{bits}_ties_to_even_cases"] += quant_stats["ties_to_even_cases"]
                            quantization_totals[f"int{bits}_clipped_before_saturation"] += quant_stats["clipped_before_saturation"]

                    trace_data = []
                    for block_id, ffn_inputs, fp32_outputs in captures_by_layer[layer_index]:
                        for position in TRACE_POSITIONS:
                            x_f32 = np.asarray(ffn_inputs[position], dtype=np.float32)
                            x_codes, x_scale, x_ties = activation_quantize(x_f32)
                            quant_outputs = {}
                            quant_stats = {}
                            for bits in (4, 8):
                                quant_outputs[bits], quant_stats[bits] = quantized_swiglu_reference(
                                    quantized[bits], x_codes, x_scale
                                )
                            quantization_totals["input_activation_ties_to_even_cases"] += x_ties
                            for bits in (4, 8):
                                quantization_totals[f"int{bits}_intermediate_ties_to_even_cases"] += quant_stats[bits]["intermediate_ties_to_even_cases"]
                            trace_data.append({
                                "block_index": block_id,
                                "position": position,
                                "input_codes": x_codes,
                                "input_scale": x_scale,
                                "activation_scale": float(x_scale),
                                "activation_max_abs": float(np.max(np.abs(x_f32))),
                                "activation_ties_to_even_cases": x_ties,
                                "fp32_output": np.asarray(fp32_outputs[position], dtype=np.float32),
                                "quantized_outputs": quant_outputs,
                                "quantized_references": {
                                    "int4": quant_stats[4],
                                    "int8": quant_stats[8],
                                },
                            })

                    trace_records = []
                    output.write(be_u32(layer_index))
                    for bits in (4, 8):
                        output.write(be_u32(bits))
                        for name, rows, cols in (
                            ("gate", 256, 128), ("up", 256, 128), ("down", 128, 256)
                        ):
                            codes, scales = quantized[bits][name]
                            if codes.shape != (rows, cols):
                                raise ValueError(f"unexpected {name} shape {codes.shape}")
                            output.write(pack_int4(codes) if bits == 4 else codes.tobytes())
                            output.write(be_f32(scales))

                        for trace in trace_data:
                            output.write(be_u32(trace["block_index"]))
                            output.write(be_u32(trace["position"]))
                            output.write(be_u32(trace["activation_ties_to_even_cases"]))
                            output.write(be_f32(np.asarray([trace["input_scale"]], dtype=np.float32)))
                            output.write(trace["input_codes"].tobytes())
                            output.write(be_f32(trace["fp32_output"]))
                            output.write(be_f32(trace["quantized_outputs"][bits]))
                            quant_output = trace["quantized_outputs"][bits]
                            delta = quant_output - trace["fp32_output"]
                            ref_stats = trace["quantized_references"]["int4" if bits == 4 else "int8"]
                            trace_records.append({
                                "format": f"int{bits}",
                                "block_index": trace["block_index"],
                                "position": trace["position"],
                                "activation_scale": trace["activation_scale"],
                                "activation_max_abs": trace["activation_max_abs"],
                                "activation_ties_to_even_cases": trace["activation_ties_to_even_cases"],
                                "quantized_reference": ref_stats,
                                "output_error_vs_fp32": {
                                    "max_abs": float(np.max(np.abs(delta))),
                                    "rmse": float(np.sqrt(np.mean(delta * delta))),
                                },
                            })
                    layer_summaries.append({
                        "layer": layer_index,
                        "mixer": model.cfg.layer_types()[layer_index],
                        "matrix_quantization": stats,
                        "traces": trace_records,
                    })

                checkpoint_records.append({
                    "variant": variant,
                    "variant_id": variant_id,
                    "seed": seed,
                    "checkpoint_sha256": checkpoint_hash,
                    "layers": layer_summaries,
                })

    output_hash = file_sha256(output_path)
    sidecar = {
        "format": "T64MTRC1",
        "format_version": 1,
        "output_sha256": output_hash,
        "output_bytes": output_path.stat().st_size,
        "exporter_sha256": file_sha256(Path(__file__).resolve()),
        "dataset": "Salesforce/wikitext-103-raw-v1 validation split",
        "data_manifest_sha256": manifest_hash,
        "tokenizer_sha256": tokenizer_hash,
        "context": context,
        "trace_blocks": [int(value) for value in block_ids],
        "trace_positions": list(TRACE_POSITIONS),
        "traces_per_layer": int(len(block_ids) * len(TRACE_POSITIONS)),
        "model_count": len(checkpoint_records),
        "quantization_totals": quantization_totals,
        "checkpoint_records": checkpoint_records,
    }
    sidecar_path = output_path.with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "binary": str(output_path),
        "binary_bytes": output_path.stat().st_size,
        "binary_sha256": output_hash,
        "sidecar": str(sidecar_path),
        "model_count": len(checkpoint_records),
        "layers": len(checkpoint_records) * 6,
        "traces": len(checkpoint_records) * 6 * sidecar["traces_per_layer"],
        "trace_blocks": sidecar["trace_blocks"],
        "trace_positions": sidecar["trace_positions"],
        "quantization_totals": quantization_totals,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
