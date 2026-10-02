#!/usr/bin/env python3
"""Export a real, pinned SmolLM2 layer-0 block fixture for the N64/Ares probe.

The pack contains selected quantized checkpoint tensors and reference outputs.
It does not contain host-computed activations as runtime inputs; the N64 ROM is
expected to compute the block intermediates from token IDs and weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
from pathlib import Path

import numpy as np


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CHECKPOINT_SHA256 = (
    "01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4"
)
PROMPT_TEXT = "In 1945 Japan"
HEADER_BYTES = 128
WEIGHT_ENTRY_BYTES = 32
REFERENCE_ENTRY_BYTES = 24
GROUP_SIZE = 64
def weight_names(layer_index: int) -> list[str]:
    prefix = f"model.layers.{layer_index}"
    return [
        "model.embed_tokens",
        f"{prefix}.self_attn.q_proj",
        f"{prefix}.self_attn.k_proj",
        f"{prefix}.self_attn.v_proj",
        f"{prefix}.self_attn.o_proj",
        f"{prefix}.mlp.gate_proj",
        f"{prefix}.mlp.up_proj",
        f"{prefix}.mlp.down_proj",
    ]
REFERENCE_NAMES = [
    "embedding",
    "input_rmsnorm",
    "q_projection_target",
    "q_rope_target",
    "k_rope_prefix",
    "v_projection_prefix",
    "attention_context_target",
    "o_projection_target",
    "attention_residual_target",
    "post_attention_rmsnorm_target",
    "gate_projection_target",
    "up_projection_target",
    "swiglu_product_target",
    "down_projection_target",
    "block_output_target_single_query",
    "block_output_target_full_prefill",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bf16_to_f32(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.uint32) << 16).view("<f4").copy()


def read_tensor(
    mm: mmap.mmap,
    data_start: int,
    index: dict,
    name: str,
    dtype_name: str,
    shape: tuple[int, ...],
    numpy_dtype: str,
) -> np.ndarray:
    info = index[name]
    if info["dtype"] != dtype_name or tuple(info["shape"]) != shape:
        raise ValueError(
            f"{name}: got {info['dtype']} {info['shape']}; expected "
            f"{dtype_name} {shape}"
        )
    start, end = info["data_offsets"]
    count = int(np.prod(shape))
    dtype = np.dtype(numpy_dtype)
    if end - start != count * dtype.itemsize:
        raise ValueError(f"{name}: tensor byte count is inconsistent")
    return np.frombuffer(
        mm, dtype=dtype, count=count, offset=data_start + start
    ).copy().reshape(shape)


def read_selected_embedding_rows(
    mm: mmap.mmap,
    data_start: int,
    index: dict,
    tensor_name: str,
    token_ids: list[int],
    groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes_info = index[tensor_name + ".weight"]
    scales_info = index[tensor_name + ".scales"]
    biases_info = index[tensor_name + ".biases"]
    vocab_size, packed_words = codes_info["shape"]
    hidden_size = packed_words * 8
    if codes_info["dtype"] != "U32" or hidden_size % GROUP_SIZE:
        raise ValueError("unexpected quantized embedding tensor layout")
    if scales_info["dtype"] != "BF16" or scales_info["shape"] != [vocab_size, groups]:
        raise ValueError("unexpected embedding scale tensor layout")
    if biases_info["dtype"] != "BF16" or biases_info["shape"] != [vocab_size, groups]:
        raise ValueError("unexpected embedding bias tensor layout")

    code_start = data_start + codes_info["data_offsets"][0]
    scale_start = data_start + scales_info["data_offsets"][0]
    bias_start = data_start + biases_info["data_offsets"][0]
    code_row_bytes = hidden_size // 2
    metadata_row_bytes = groups * 2
    rows_u8 = np.empty((len(token_ids), code_row_bytes), dtype=np.uint8)
    scales_bf16 = np.empty((len(token_ids), groups), dtype="<u2")
    biases_bf16 = np.empty((len(token_ids), groups), dtype="<u2")
    for out_row, token_id in enumerate(token_ids):
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"token ID {token_id} is outside embedding vocabulary")
        raw_codes = np.frombuffer(
            mm, dtype=np.uint8, count=code_row_bytes,
            offset=code_start + token_id * code_row_bytes,
        )
        rows_u8[out_row] = raw_codes
        scales_bf16[out_row] = np.frombuffer(
            mm, dtype="<u2", count=groups,
            offset=scale_start + token_id * metadata_row_bytes,
        )
        biases_bf16[out_row] = np.frombuffer(
            mm, dtype="<u2", count=groups,
            offset=bias_start + token_id * metadata_row_bytes,
        )

    codes = np.empty((len(token_ids), hidden_size), dtype=np.uint8)
    codes[:, 0::2] = rows_u8 & 0x0F
    codes[:, 1::2] = rows_u8 >> 4
    return codes, bf16_to_f32(scales_bf16), bf16_to_f32(biases_bf16)


def read_quantized_matrix(
    mm: mmap.mmap,
    data_start: int,
    index: dict,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weight_info = index[name + ".weight"]
    if weight_info["dtype"] != "U32" or len(weight_info["shape"]) != 2:
        raise ValueError(f"{name}: expected a quantized U32 matrix")
    rows, packed_words = weight_info["shape"]
    cols = packed_words * 8
    groups = cols // GROUP_SIZE
    codes = read_tensor(
        mm, data_start, index, name + ".weight", "U32",
        (rows, packed_words), "<u4"
    )
    expanded = np.empty((rows, cols), dtype=np.uint8)
    for nibble in range(8):
        expanded[:, nibble::8] = ((codes >> (4 * nibble)) & 0x0F).astype(np.uint8)
    scales_bf16 = read_tensor(
        mm, data_start, index, name + ".scales", "BF16",
        (rows, groups), "<u2"
    )
    biases_bf16 = read_tensor(
        mm, data_start, index, name + ".biases", "BF16",
        (rows, groups), "<u2"
    )
    return expanded, bf16_to_f32(scales_bf16), bf16_to_f32(biases_bf16)


def group_major_packed(codes: np.ndarray, signed: bool) -> bytes:
    rows, cols = codes.shape
    if cols % GROUP_SIZE or cols % 2:
        raise ValueError("matrix width must be an even multiple of group size")
    if signed:
        nibble_codes = ((codes.astype(np.int16) - 8) & 0x0F).astype(np.uint8)
    else:
        nibble_codes = codes
    groups = cols // GROUP_SIZE
    grouped = nibble_codes.reshape(rows, groups, GROUP_SIZE)
    packed = grouped[:, :, 0::2] | (grouped[:, :, 1::2] << 4)
    return packed.transpose(1, 0, 2).copy().tobytes(order="C")


def capture_references(
    model, token_ids: list[int], target: int, layer_index: int,
    input_activations: np.ndarray | None,
) -> dict[str, np.ndarray]:
    import mlx.core as mx
    import mlx.nn as nn
    if layer_index == 0:
        if input_activations is not None:
            raise ValueError("layer 0 receives token embeddings, not external states")
        x = model.model.embed_tokens(mx.array([token_ids], dtype=mx.int32))
    else:
        if input_activations is None:
            raise ValueError("layers after 0 require captured previous-layer activations")
        x = mx.array(input_activations[None, :, :], dtype=mx.float32)
    layer = model.model.layers[layer_index]
    attention = layer.self_attn
    normalized = layer.input_layernorm(x)
    q_projected = attention.q_proj(normalized)
    k_projected = attention.k_proj(normalized)
    v_projected = attention.v_proj(normalized)

    q = q_projected.reshape(1, len(token_ids), attention.n_heads, -1).transpose(0, 2, 1, 3)
    k = k_projected.reshape(1, len(token_ids), attention.n_kv_heads, -1).transpose(0, 2, 1, 3)
    v = v_projected.reshape(1, len(token_ids), attention.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q_rotated = attention.rope(q)
    k_rotated = attention.rope(k)
    context = mx.fast.scaled_dot_product_attention(
        q_rotated[:, :, target:target + 1, :],
        k_rotated,
        v,
        scale=attention.scale,
        mask=None,
    )
    context = context.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    o_projected = attention.o_proj(context)
    residual = x[:, target:target + 1, :] + o_projected
    post_norm = layer.post_attention_layernorm(residual)
    gate = layer.mlp.gate_proj(post_norm)
    up = layer.mlp.up_proj(post_norm)
    swiglu = nn.silu(gate) * up
    down = layer.mlp.down_proj(swiglu)
    output = residual + down

    full_layer_output = layer(x, mask="causal")[:, target:target + 1, :]
    mx.eval(output, full_layer_output)
    manual_gap = float(mx.max(mx.abs(output.astype(mx.float32) - full_layer_output.astype(mx.float32))).item())
    # MLX can select different BF16 accumulation paths for a 1-query attention
    # call and a full-prefill call. Preserve the measured discrepancy in the
    # manifest; reject only a gap large enough to suggest a graph/mask error.
    if manual_gap > 0.25:
        raise ValueError(f"manual target-position block path disagrees with full layer: {manual_gap}")

    q_target = q_projected[:, target, :]
    q_rope_target = q_rotated[:, :, target, :].reshape(1, 1, -1)
    k_rope = k_rotated.transpose(0, 2, 1, 3).reshape(1, len(token_ids), -1)
    values = v_projected
    arrays = {
        "embedding": x,
        "input_rmsnorm": normalized,
        "q_projection_target": q_target,
        "q_rope_target": q_rope_target,
        "k_rope_prefix": k_rope,
        "v_projection_prefix": values,
        "attention_context_target": context,
        "o_projection_target": o_projected,
        "attention_residual_target": residual,
        "post_attention_rmsnorm_target": post_norm,
        "gate_projection_target": gate,
        "up_projection_target": up,
        "swiglu_product_target": swiglu,
        "down_projection_target": down,
        "block_output_target_single_query": output,
        "block_output_target_full_prefill": full_layer_output,
    }
    output_arrays: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        value = value.astype(mx.float32)
        mx.eval(value)
        output_arrays[name] = np.asarray(value).reshape(-1)
    output_arrays["__manual_gap"] = np.asarray([manual_gap], dtype=np.float32)
    return output_arrays


def align(value: int, boundary: int = 64) -> int:
    return (value + boundary - 1) // boundary * boundary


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
        help="output pack; defaults to a layer-indexed file in the NVM evaluation directory",
    )
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--input-activations", type=Path,
                        help="little-endian FP32 [37, hidden] captured from the previous N64 layer")
    parser.add_argument("--reference-source", choices=("mlx", "host-oracle"),
                        default="mlx")
    parser.add_argument("--token-source-pack", type=Path,
                        help="pack whose prompt IDs define the fixed fixture")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    layer_index = args.layer_index
    if not 0 <= layer_index < 30:
        raise ValueError("layer index must be between 0 and 29")
    if (layer_index == 0) != (args.input_activations is None):
        raise ValueError("layer 0 must omit input activations; later layers must provide them")
    if args.reference_source == "host-oracle" and layer_index == 0:
        raise ValueError("host-oracle pack mode is intended for layers after layer 0")
    output = (args.output or Path(
        "eval_outputs/open_checkpoints/evaluations/"
        "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/"
        f"n64-layer-probe/smol-layer{layer_index}-block-g64.bin"
    )).resolve()
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError(f"checkpoint hash mismatch: {checkpoint_hash}")

    with checkpoint.open("rb") as source:
        header_len = struct.unpack("<Q", source.read(8))[0]
        tensor_index = json.loads(source.read(header_len))
        tensor_data_start = 8 + header_len
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            token_embedding_shape = tensor_index["model.embed_tokens.weight"]["shape"]
            hidden_size = token_embedding_shape[1] * 8
            model_config_path = checkpoint.parent / "config.json"
            config = json.loads(model_config_path.read_text())
            if hidden_size != config["hidden_size"]:
                raise ValueError("quantized embedding width and config disagree")
            if hidden_size % config["num_attention_heads"]:
                raise ValueError("hidden size is not divisible by attention head count")
            head_dim = hidden_size // config["num_attention_heads"]
            if hidden_size % GROUP_SIZE:
                raise ValueError("hidden size must divide group size")
            groups = hidden_size // GROUP_SIZE

            model = None
            tokenizer = None
            if args.reference_source == "mlx":
                from mlx_lm import load as load_mlx_model
                model, tokenizer = load_mlx_model(str(checkpoint.parent), lazy=False)
                token_ids = [
                    int(token)
                    for token in tokenizer.apply_chat_template(
                        [{"role": "user", "content": PROMPT_TEXT}],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                ]
            else:
                token_source = args.token_source_pack or Path(
                    "eval_outputs/open_checkpoints/evaluations/"
                    "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/"
                    "n64-layer-probe/smol-layer0-prefill-g64-with-oracle.bin"
                )
                source_bytes = token_source.resolve().read_bytes()
                if source_bytes[:8] != b"T64SMB01":
                    raise ValueError("token source pack has an invalid magic")
                source_seq_len = struct.unpack_from(">I", source_bytes, 16)[0]
                source_token_offset = struct.unpack_from(">I", source_bytes, 48)[0]
                token_ids = [
                    struct.unpack_from(">I", source_bytes,
                        source_token_offset + i * 4)[0]
                    for i in range(source_seq_len)
                ]
            target = len(token_ids) - 1
            if len(token_ids) != 37:
                raise ValueError(f"pinned chat template changed length: {len(token_ids)}")
            input_activations = None
            input_activation_hash = None
            if args.input_activations is not None:
                input_path = args.input_activations.resolve()
                input_activations = np.fromfile(input_path, dtype="<f4")
                if input_activations.size != len(token_ids) * hidden_size:
                    raise ValueError(
                        "captured input activation count does not match [37, hidden]"
                    )
                input_activations = input_activations.reshape(len(token_ids), hidden_size)
                if not np.all(np.isfinite(input_activations)):
                    raise ValueError("captured input activations contain non-finite values")
                input_activation_hash = sha256_file(input_path)
            if args.reference_source == "mlx":
                references = capture_references(
                    model, token_ids, target, layer_index, input_activations
                )
                manual_gap = float(references.pop("__manual_gap")[0])
            else:
                seq_len = len(token_ids)
                kv_width = config["num_key_value_heads"] * head_dim
                reference_shapes = [
                    (seq_len, hidden_size), (seq_len, hidden_size),
                    (hidden_size,), (hidden_size,), (seq_len, kv_width),
                    (seq_len, kv_width), (hidden_size,), (hidden_size,),
                    (hidden_size,), (hidden_size,), (config["intermediate_size"],),
                    (config["intermediate_size"],), (config["intermediate_size"],),
                    (hidden_size,), (hidden_size,), (hidden_size,),
                ]
                references = {
                    name: np.zeros(shape, dtype=np.float32).reshape(-1)
                    for name, shape in zip(REFERENCE_NAMES, reference_shapes)
                }
                references["embedding"] = input_activations.reshape(-1).copy()
                manual_gap = None
            layer_weight_names = weight_names(layer_index)

            embedding_codes, embedding_scales, embedding_biases = read_selected_embedding_rows(
                mm, tensor_data_start, tensor_index, "model.embed_tokens",
                token_ids, groups,
            )
            matrices: list[tuple[str, int, int, bool, bytes, bytes, bytes]] = []
            matrices.append((
                layer_weight_names[0], len(token_ids), hidden_size, False,
                group_major_packed(embedding_codes, signed=False),
                embedding_scales.astype("<f4", copy=False).tobytes(order="C"),
                embedding_biases.astype("<f4", copy=False).tobytes(order="C"),
            ))
            for name in layer_weight_names[1:]:
                codes, scales, biases = read_quantized_matrix(
                    mm, tensor_data_start, tensor_index, name
                )
                rows, cols = codes.shape
                matrices.append((
                    name, rows, cols, True,
                    group_major_packed(codes, signed=True),
                    scales.astype("<f4", copy=False).tobytes(order="C"),
                    biases.astype("<f4", copy=False).tobytes(order="C"),
                ))
            norm1 = read_tensor(
                mm, tensor_data_start, tensor_index,
                f"model.layers.{layer_index}.input_layernorm.weight", "BF16",
                (hidden_size,), "<u2",
            )
            norm2 = read_tensor(
                mm, tensor_data_start, tensor_index,
                f"model.layers.{layer_index}.post_attention_layernorm.weight", "BF16",
                (hidden_size,), "<u2",
            )

    weight_dir_offset = HEADER_BYTES
    ref_dir_offset = weight_dir_offset + len(matrices) * WEIGHT_ENTRY_BYTES
    ref_dir_size = len(REFERENCE_NAMES) * REFERENCE_ENTRY_BYTES
    data_offset = align(ref_dir_offset + ref_dir_size, 64)
    body = bytearray(data_offset)

    token_offset = len(body)
    body.extend(b"".join(struct.pack(">I", token) for token in token_ids))
    norm1_offset = align(len(body), 16)
    body.extend(bytes(norm1_offset - len(body)))
    norm1_f32 = bf16_to_f32(norm1)
    body.extend(norm1_f32.astype("<f4", copy=False).tobytes(order="C"))
    norm2_offset = align(len(body), 16)
    body.extend(bytes(norm2_offset - len(body)))
    norm2_f32 = bf16_to_f32(norm2)
    body.extend(norm2_f32.astype("<f4", copy=False).tobytes(order="C"))
    input_state_offset = 0
    if input_activations is not None:
        input_state_offset = align(len(body), 16)
        body.extend(bytes(input_state_offset - len(body)))
        body.extend(input_activations.astype("<f4", copy=False).tobytes(order="C"))

    weight_entries = []
    matrix_manifest = []
    for name, rows, cols, signed, packed, scale_bytes, bias_bytes in matrices:
        packed_offset = align(len(body), 16)
        body.extend(bytes(packed_offset - len(body)))
        body.extend(packed)
        scales_offset = align(len(body), 16)
        body.extend(bytes(scales_offset - len(body)))
        body.extend(scale_bytes)
        biases_offset = align(len(body), 16)
        body.extend(bytes(biases_offset - len(body)))
        body.extend(bias_bytes)
        group_count = cols // GROUP_SIZE
        weight_entries.append((
            rows, cols, group_count, 1 if signed else 0,
            packed_offset, scales_offset, biases_offset, len(packed),
        ))
        matrix_manifest.append({
            "name": name,
            "rows": rows,
            "cols": cols,
            "group_count": group_count,
            "signed_nibbles": signed,
            "packed_offset": packed_offset,
            "scale_offset": scales_offset,
            "bias_offset": biases_offset,
            "packed_bytes": len(packed),
            "scale_bytes": len(scale_bytes),
            "bias_bytes": len(bias_bytes),
        })

    references_entries = []
    reference_manifest = []
    for reference_id, name in enumerate(REFERENCE_NAMES):
        values = references[name].astype("<f4", copy=False)
        offset = align(len(body), 16)
        body.extend(bytes(offset - len(body)))
        raw = values.tobytes(order="C")
        body.extend(raw)
        if name in ("embedding", "input_rmsnorm"):
            rows, cols = len(token_ids), hidden_size
        elif name in ("k_rope_prefix", "v_projection_prefix"):
            rows, cols = len(token_ids), config["num_key_value_heads"] * head_dim
        elif name in ("gate_projection_target", "up_projection_target", "swiglu_product_target"):
            rows, cols = 1, config["intermediate_size"]
        else:
            rows, cols = 1, int(values.size)
        references_entries.append((reference_id, rows, cols, offset, len(raw), 1))
        reference_manifest.append({
            "id": reference_id,
            "name": name,
            "shape": [rows, cols],
            "offset": offset,
            "bytes": len(raw),
        })

    if len(body) > 0xFFFFFFFF:
        raise ValueError("fixture exceeds 32-bit pack offset range")
    header = bytearray(HEADER_BYTES)
    header[:8] = b"T64SMB01"
    struct.pack_into(">12I", header, 8,
                     1, len(body), len(token_ids), target, hidden_size,
                     config["intermediate_size"], config["num_attention_heads"],
                     config["num_key_value_heads"], head_dim, GROUP_SIZE,
                     token_offset, norm1_offset)
    struct.pack_into(">II", header, 56, norm2_offset, weight_dir_offset)
    struct.pack_into(">II", header, 64, ref_dir_offset, len(references_entries))
    struct.pack_into(">I", header, 72, data_offset)
    struct.pack_into("<ff", header, 76, float(config["rope_theta"]), float(config["rms_norm_eps"]))
    struct.pack_into(">II", header, 84, layer_index, input_state_offset)
    struct.pack_into(">I", header, 92, 1 if args.reference_source == "host-oracle" else 0)
    body[:HEADER_BYTES] = header
    for i, entry in enumerate(weight_entries):
        struct.pack_into(">8I", body, weight_dir_offset + i * WEIGHT_ENTRY_BYTES, *entry)
    for i, entry in enumerate(references_entries):
        struct.pack_into(">6I", body, ref_dir_offset + i * REFERENCE_ENTRY_BYTES, *entry)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(body)
    manifest = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantized_checkpoint_sha256": checkpoint_hash,
        "prompt_text": PROMPT_TEXT,
        "prompt_ids": token_ids,
        "prompt_length": len(token_ids),
        "target_position": target,
        "layer_index": layer_index,
        "input_activations_sha256": input_activation_hash,
        "target_token_id": token_ids[target],
        "target_token_text": (
            tokenizer.decode([token_ids[target]]) if tokenizer is not None else None
        ),
        "target_is_generation_prefix_end": True,
        "chat_template": "pinned tokenizer.apply_chat_template(add_generation_prompt=True)",
        "activation_quantization": "per-vector symmetric int16, max_abs/32767, ties-to-even",
        "weight_encoding": "group-major packed affine INT4; projection nibbles centered to signed [-8,7]; embedding nibbles remain unsigned [0,15]",
        "quantized_matrix_count": len(matrices) - 1,
        "matrix_weight_entries": matrix_manifest,
        "reference_entries": reference_manifest,
        "reference_source": (
            "pinned MLX-LM module outputs from the same quantized checkpoint"
            if args.reference_source == "mlx"
            else "host arithmetic oracle replaces placeholders after pack export"
        ),
        "reference_mode": args.reference_source,
        "reference_manual_block_vs_full_layer_max_abs": manual_gap,
        "weight_directory_offset": weight_dir_offset,
        "reference_directory_offset": ref_dir_offset,
        "data_offset": data_offset,
        "pack_bytes": len(body),
        "pack_sha256": hashlib.sha256(body).hexdigest(),
    }
    manifest_path = output.with_suffix(output.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
