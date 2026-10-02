#!/usr/bin/env python3
"""Export one pinned SmolLM2 groupwise-INT4 projection for an N64 probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load as load_mlx_model


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
QUANTIZED_CHECKPOINT_SHA256 = (
    "01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4"
)
TENSOR_PREFIX = "model.layers.0.self_attn.q_proj."
ROWS = 576
COLS = 576
GROUP_SIZE = 64
GROUPS = COLS // GROUP_SIZE
HEADER_BYTES = 64
PROMPT_TEXT = "In 1945 Japan"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes(mm: mmap.mmap, data_start: int, header: dict, name: str,
                 expected_dtype: str, shape: tuple[int, ...], numpy_dtype: str) -> np.ndarray:
    info = header[name]
    if info["dtype"] != expected_dtype or tuple(info["shape"]) != shape:
        raise ValueError(
            f"{name}: got {info['dtype']} {info['shape']}, expected "
            f"{expected_dtype} {shape}"
        )
    start, end = info["data_offsets"]
    dtype = np.dtype(numpy_dtype)
    expected_bytes = int(np.prod(shape)) * dtype.itemsize
    if end - start != expected_bytes:
        raise ValueError(f"{name}: unexpected byte count {end - start}")
    return np.frombuffer(
        mm, dtype=dtype, count=int(np.prod(shape)), offset=data_start + start
    ).copy().reshape(shape)


def bfloat16_to_float32(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.uint32) << 16
    return bits.view("<f4").copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "eval_outputs/open_checkpoints/"
            "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/"
            "mlx-int4-group64/model.safetensors"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "eval_outputs/open_checkpoints/evaluations/"
            "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/"
            "n64-layer-probe/smol-layer0-qproj-g64-real-input.bin"
        ),
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != QUANTIZED_CHECKPOINT_SHA256:
        raise ValueError(
            "Pinned groupwise checkpoint hash changed: "
            f"{checkpoint_hash} != {QUANTIZED_CHECKPOINT_SHA256}"
        )

    with checkpoint.open("rb") as source:
        header_bytes = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_bytes))
        data_start = 8 + header_bytes
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            q = tensor_bytes(
                mm, data_start, header, TENSOR_PREFIX + "weight", "U32",
                (ROWS, COLS // 8), "<u4"
            )
            scale_bf16 = tensor_bytes(
                mm, data_start, header, TENSOR_PREFIX + "scales", "BF16",
                (ROWS, GROUPS), "<u2"
            )
            bias_bf16 = tensor_bytes(
                mm, data_start, header, TENSOR_PREFIX + "biases", "BF16",
                (ROWS, GROUPS), "<u2"
            )

    scales = bfloat16_to_float32(scale_bf16)
    biases = bfloat16_to_float32(bias_bf16)
    # Capture a real layer-0 input from the pinned model and official chat template.
    model, tokenizer = load_mlx_model(str(checkpoint.parent), lazy=False)
    prompt_ids = [
        int(token)
        for token in tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT_TEXT}],
            tokenize=True,
            add_generation_prompt=True,
        )
    ]
    content_ids = [
        int(token)
        for token in tokenizer.encode(PROMPT_TEXT, add_special_tokens=False)
    ]
    content_starts = [
        index
        for index in range(len(prompt_ids) - len(content_ids) + 1)
        if prompt_ids[index:index + len(content_ids)] == content_ids
    ]
    if len(content_starts) != 1:
        raise ValueError(f"could not uniquely locate prompt text tokens: {content_starts}")
    activation_position = content_starts[0] + len(content_ids) - 1
    layer0 = model.model.layers[0]
    embedded = model.model.embed_tokens(mx.array([prompt_ids], dtype=mx.int32))
    normalized = layer0.input_layernorm(embedded)
    model_projection = layer0.self_attn.q_proj(normalized)
    mx_activation = normalized[0, activation_position].astype(mx.float32)
    model_projection = model_projection[0, activation_position].astype(mx.float32)
    mx.eval(mx_activation, model_projection)
    activation_float = np.asarray(mx_activation, dtype=np.float32)
    model_reference = np.asarray(model_projection, dtype=np.float32)
    if activation_float.shape != (COLS,) or model_reference.shape != (ROWS,):
        raise ValueError("captured layer-0 activation or Q projection has wrong shape")

    activation_scale = float(np.max(np.abs(activation_float))) / 32767.0
    if activation_scale == 0.0:
        activation_scale = 1.0
    activation = np.rint(activation_float / activation_scale)
    activation = np.clip(activation, -32767, 32767).astype("<i2")
    quantized_activation_float = activation.astype(np.float32) * activation_scale

    quantized_weights = mx.array(q)
    mx_scales = mx.array(scales)
    mx_biases = mx.array(biases)
    quantized_reference = mx.quantized_matmul(
        mx.array(quantized_activation_float[None, :]),
        quantized_weights,
        mx_scales,
        mx_biases,
        transpose=True,
        group_size=GROUP_SIZE,
        bits=4,
        mode="affine",
    )[0]
    original_input_reference = mx.quantized_matmul(
        mx.array(activation_float[None, :]),
        quantized_weights,
        mx_scales,
        mx_biases,
        transpose=True,
        group_size=GROUP_SIZE,
        bits=4,
        mode="affine",
    )[0]
    dequantized = mx.dequantize(
        quantized_weights, mx_scales, mx_biases,
        group_size=GROUP_SIZE, bits=4, mode="affine"
    )
    dequantized_reference = dequantized @ mx.array(quantized_activation_float)
    mx.eval(quantized_reference, original_input_reference, dequantized_reference)
    quantized_reference = np.asarray(quantized_reference, dtype=np.float32)
    original_input_reference = np.asarray(original_input_reference, dtype=np.float32)
    dequantized_reference = np.asarray(dequantized_reference, dtype=np.float32)
    direct_vs_dequantized = float(
        np.max(np.abs(quantized_reference - dequantized_reference))
    )
    if direct_vs_dequantized > 0.02:
        raise ValueError(
            "MLX quantized matmul disagrees materially with dequantize-plus-matvec: "
            f"{direct_vs_dequantized}"
        )
    model_vs_direct = float(np.max(np.abs(model_reference - original_input_reference)))
    quantized_vs_model = float(np.max(np.abs(quantized_reference - model_reference)))
    activation_quant_error = quantized_reference - original_input_reference
    activation_quant_max_abs = float(np.max(np.abs(activation_quant_error)))
    activation_quant_rmse = float(
        np.sqrt(np.mean(np.square(activation_quant_error, dtype=np.float64)))
    )
    reference_bytes = quantized_reference.astype("<f4", copy=False).tobytes(order="C")
    model_reference_bytes = model_reference.astype("<f4", copy=False).tobytes(order="C")

    q_bytes = q.tobytes(order="C")
    scale_bytes = scales.astype("<f4", copy=False).tobytes(order="C")
    bias_bytes = biases.astype("<f4", copy=False).tobytes(order="C")
    activation_bytes = activation.tobytes(order="C")
    activation_scale_bytes = struct.pack("<f", activation_scale)
    payload = (
        q_bytes + scale_bytes + bias_bytes + activation_bytes + reference_bytes
        + activation_scale_bytes + model_reference_bytes
    )

    header_out = bytearray(HEADER_BYTES)
    header_out[:8] = b"T64G64Q2"
    struct.pack_into(">IIIIIIIIII", header_out, 8,
                     1, ROWS, COLS, GROUP_SIZE, GROUPS, len(q_bytes),
                     ROWS * GROUPS, ROWS * GROUPS, COLS, ROWS)
    struct.pack_into(">III", header_out, 48, 1, 1, ROWS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header_out + payload)

    manifest = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantized_checkpoint_sha256": checkpoint_hash,
        "tensor": TENSOR_PREFIX + "weight",
        "scale_tensor": TENSOR_PREFIX + "scales",
        "bias_tensor": TENSOR_PREFIX + "biases",
        "tensor_shape": [ROWS, COLS],
        "group_size": GROUP_SIZE,
        "groups": GROUPS,
        "weight_encoding": "MLX affine INT4, U32 nibble packing, low nibble first",
        "prompt_text": PROMPT_TEXT,
        "prompt_token_ids": prompt_ids,
        "activation_token_position": activation_position,
        "activation_token_id": prompt_ids[activation_position],
        "activation_token_text": tokenizer.decode([prompt_ids[activation_position]]),
        "activation_source": "pinned MLX-LM layer-0 input_layernorm output for final prompt-content token",
        "activation_quantization": "symmetric int16, max_abs/32767 scale, NumPy ties-to-even",
        "activation_scale": activation_scale,
        "reference": "MLX quantized_matmul on quantized activation, group_size=64, bits=4",
        "original_model_reference": "pinned MLX-LM layer-0 q_proj output on original BF16 activation",
        "direct_mlx_vs_dequantized_matmul_max_abs": direct_vs_dequantized,
        "loaded_bf16_module_vs_fp32_direct_max_abs": model_vs_direct,
        "quantized_input_vs_model_output_max_abs": quantized_vs_model,
        "int16_activation_quantization_vs_fp32_direct_max_abs": activation_quant_max_abs,
        "int16_activation_quantization_vs_fp32_direct_rmse": activation_quant_rmse,
        "payload_bytes": len(payload),
        "pack_bytes": len(header_out) + len(payload),
        "pack_sha256": hashlib.sha256(header_out + payload).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "model_reference_sha256": hashlib.sha256(model_reference_bytes).hexdigest(),
        "reference_max_abs": float(np.max(np.abs(quantized_reference))),
    }
    manifest_path = output.with_suffix(output.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
