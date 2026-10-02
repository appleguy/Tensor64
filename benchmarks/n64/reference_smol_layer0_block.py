#!/usr/bin/env python3
"""FP32 stage-rounded host oracle for the packed SmolLM2 block fixture.

RMS accumulation uses FP64 like the N64 C path; transcendental functions use
the host math library, so bitwise equivalence is not expected for all stages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np


DEFAULT_PACK = Path(
    "eval_outputs/open_checkpoints/evaluations/"
    "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac/"
    "n64-layer-probe/smol-layer0-block-g64.bin"
)
REF_NAMES = [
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
REFERENCE_TABLE_NAMES = (
    REF_NAMES + [f"oracle_{name}" for name in REF_NAMES] +
    ["oracle_full_prefill_block_output"]
)


def be_u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


def le_f32(data: bytes, offset: int = 0) -> np.float32:
    return np.frombuffer(data, dtype="<f4", count=1, offset=offset)[0]


class Pack:
    def __init__(self, path: Path):
        self.path = path
        self.data = path.read_bytes()
        if self.data[:8] != b"T64SMB01" or be_u32(self.data, 8) != 1:
            raise ValueError("unsupported Smol layer-0 block pack")
        self.total_bytes = be_u32(self.data, 12)
        self.seq_len = be_u32(self.data, 16)
        self.target = be_u32(self.data, 20)
        self.hidden = be_u32(self.data, 24)
        self.ffn = be_u32(self.data, 28)
        self.q_heads = be_u32(self.data, 32)
        self.kv_heads = be_u32(self.data, 36)
        self.head_dim = be_u32(self.data, 40)
        self.group = be_u32(self.data, 44)
        self.token_offset = be_u32(self.data, 48)
        self.norm1_offset = be_u32(self.data, 52)
        self.norm2_offset = be_u32(self.data, 56)
        self.weight_dir = be_u32(self.data, 60)
        self.ref_dir = be_u32(self.data, 64)
        self.ref_count = be_u32(self.data, 68)
        self.data_offset = be_u32(self.data, 72)
        self.rope_theta = le_f32(self.data, 76)
        self.rms_eps = le_f32(self.data, 80)
        self.layer_index = be_u32(self.data, 84)
        self.input_state_offset = be_u32(self.data, 88)
        self.reference_mode = be_u32(self.data, 92)
        if self.total_bytes != len(self.data) or self.ref_count not in (
            len(REF_NAMES), 2 * len(REF_NAMES), len(REFERENCE_TABLE_NAMES)
        ):
            raise ValueError("pack length or reference count mismatch")
        if self.layer_index >= 30 or (
            self.layer_index == 0 and self.input_state_offset != 0
        ) or (
            self.layer_index > 0 and (
                self.input_state_offset == 0 or
                self.input_state_offset + self.seq_len * self.hidden * 4 > len(self.data)
            )
        ) or self.reference_mode not in (0, 1):
            raise ValueError("layer index or external activation offset is invalid")
        self.token_ids = [
            be_u32(self.data, self.token_offset + i * 4)
            for i in range(self.seq_len)
        ]
        self.weights = []
        for i in range(8):
            off = self.weight_dir + i * 32
            rows, cols, groups, signed, packed_off, scales_off, biases_off, packed_len = (
                be_u32(self.data, off + j * 4) for j in range(8)
            )
            codes = self.data[packed_off:packed_off + packed_len]
            scales = np.frombuffer(
                self.data, dtype="<f4", count=rows * groups, offset=scales_off
            ).reshape(rows, groups)
            biases = np.frombuffer(
                self.data, dtype="<f4", count=rows * groups, offset=biases_off
            ).reshape(rows, groups)
            self.weights.append({
                "rows": rows,
                "cols": cols,
                "groups": groups,
                "signed": bool(signed),
                "codes": codes,
                "scales": scales,
                "biases": biases,
            })
        self.references = []
        self.reference_meta = []
        for i in range(self.ref_count):
            off = self.ref_dir + i * 24
            ref_id, rows, cols, data_off, byte_count, dtype = (
                be_u32(self.data, off + j * 4) for j in range(6)
            )
            if ref_id != i or dtype != 1 or byte_count != rows * cols * 4:
                raise ValueError(f"invalid reference directory entry {i}")
            self.references.append(np.frombuffer(
                self.data, dtype="<f4", count=rows * cols, offset=data_off
            ))
            self.reference_meta.append((rows, cols, byte_count, dtype))

    def matrix_group(self, matrix_id: int, group: int) -> np.ndarray:
        matrix = self.weights[matrix_id]
        rows = matrix["rows"]
        group_stride = rows * (self.group // 2)
        start = group * group_stride
        packed = np.frombuffer(
            matrix["codes"], dtype=np.uint8,
            count=group_stride, offset=start,
        ).reshape(rows, self.group // 2)
        codes = np.empty((rows, self.group), dtype=np.int8)
        unsigned = np.empty((rows, self.group), dtype=np.uint8)
        unsigned[:, 0::2] = packed & 0x0F
        unsigned[:, 1::2] = packed >> 4
        if matrix["signed"]:
            signed = unsigned.astype(np.int16)
            signed[signed >= 8] -= 16
            codes[:, :] = signed
        else:
            codes[:, :] = unsigned
        return codes


def f32(value) -> np.float32:
    return np.float32(value)


def decode_embeddings(pack: Pack) -> np.ndarray:
    if pack.layer_index > 0:
        count = pack.seq_len * pack.hidden
        values = np.frombuffer(
            pack.data, dtype="<f4", count=count,
            offset=pack.input_state_offset,
        )
        return values.reshape(pack.seq_len, pack.hidden).copy()
    matrix = pack.weights[0]
    rows, cols = matrix["rows"], matrix["cols"]
    output = np.zeros((rows, cols), dtype=np.float32)
    for group in range(matrix["groups"]):
        group_codes = pack.matrix_group(0, group).astype(np.int16)
        for row in range(rows):
            scale = matrix["scales"][row, group]
            bias = matrix["biases"][row, group]
            for col in range(pack.group):
                product = f32(scale * f32(group_codes[row, col]))
                output[row, group * pack.group + col] = f32(product + bias)
    return output


def rms_norm(x: np.ndarray, weight_data: bytes, offset: int,
             epsilon: np.float32) -> np.ndarray:
    rows, width = x.shape
    weights = np.frombuffer(weight_data, dtype="<f4", count=width, offset=offset)
    output = np.empty_like(x, dtype=np.float32)
    for row in range(rows):
        square_sum = 0.0
        for value in x[row]:
            square_sum += float(value) * float(value)
        mean_square = f32(square_sum / width)
        inverse = f32(1.0 / math.sqrt(float(f32(mean_square + epsilon))))
        for col in range(width):
            first = f32(x[row, col] * inverse)
            output[row, col] = f32(first * weights[col])
    return output


def quantize_vector(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    maximum = f32(np.max(np.abs(x)))
    scale = f32(1.0) if maximum == 0 else f32(maximum / f32(32767.0))
    q = np.rint((x / scale).astype(np.float32))
    return np.clip(q, -32767, 32767).astype(np.int16), scale


def project(pack: Pack, matrix_id: int, inputs: np.ndarray) -> np.ndarray:
    matrix = pack.weights[matrix_id]
    vectors, cols = inputs.shape
    rows, groups = matrix["rows"], matrix["groups"]
    if cols != matrix["cols"]:
        raise ValueError(f"matrix {matrix_id}: input width {cols} != {matrix['cols']}")
    output = np.zeros((vectors, rows), dtype=np.float32)
    group_weights = [pack.matrix_group(matrix_id, g).astype(np.int32)
                     for g in range(groups)]
    for vector in range(vectors):
        quantized, activation_scale = quantize_vector(inputs[vector])
        q_groups = quantized.reshape(groups, pack.group)
        group_sums = [int(np.sum(q_groups[g], dtype=np.int32)) for g in range(groups)]
        dots = [np.sum(group_weights[g] * q_groups[g].astype(np.int32)[None, :],
                       axis=1, dtype=np.int64).astype(np.int32)
                for g in range(groups)]
        for row in range(rows):
            accumulated = f32(0.0)
            for group in range(groups):
                scale = matrix["scales"][row, group]
                bias = matrix["biases"][row, group]
                dot_term = f32(scale * f32(dots[group][row]))
                shifted_scale = f32(bias + f32(f32(8.0) * scale))
                bias_term = f32(shifted_scale * f32(group_sums[group]))
                group_term = f32(dot_term + bias_term)
                scaled_term = f32(group_term * activation_scale)
                accumulated = f32(accumulated + scaled_term)
            output[vector, row] = accumulated
    return output


def rotate_rope(values: np.ndarray, positions: list[int], heads: int,
                head_dim: int, theta: np.float32) -> np.ndarray:
    output = values.reshape(len(positions), heads, head_dim).astype(np.float32, copy=True)
    half = head_dim // 2
    for row, position in enumerate(positions):
        for head in range(heads):
            for pair in range(half):
                exponent = f32(f32(-2.0 * pair) / f32(head_dim))
                inverse = f32(np.power(theta, exponent))
                angle = f32(f32(position) * inverse)
                cosine = f32(np.cos(angle))
                sine = f32(np.sin(angle))
                first = output[row, head, pair]
                second = output[row, head, pair + half]
                output[row, head, pair] = f32(f32(first * cosine) - f32(second * sine))
                output[row, head, pair + half] = f32(f32(first * sine) + f32(second * cosine))
    return output.reshape(len(positions), heads * head_dim)


def attention(pack: Pack, q: np.ndarray, k: np.ndarray,
              v: np.ndarray) -> np.ndarray:
    seq_len = len(k)
    output = np.empty(pack.hidden, dtype=np.float32)
    q_heads, kv_heads, head_dim = pack.q_heads, pack.kv_heads, pack.head_dim
    heads_per_kv = q_heads // kv_heads
    scale = f32(1.0 / math.sqrt(head_dim))
    for head in range(q_heads):
        kv_head = head // heads_per_kv
        qh = q[head * head_dim:(head + 1) * head_dim]
        scores = np.empty(seq_len, dtype=np.float32)
        maximum = f32(-np.inf)
        for position in range(seq_len):
            kh = k[position, kv_head * head_dim:(kv_head + 1) * head_dim]
            dot = f32(0.0)
            for i in range(head_dim):
                dot = f32(dot + f32(qh[i] * kh[i]))
            scores[position] = f32(dot * scale)
            maximum = max(maximum, scores[position])
        probabilities = np.empty(seq_len, dtype=np.float32)
        denominator = f32(0.0)
        for position in range(seq_len):
            probabilities[position] = f32(np.exp(f32(scores[position] - maximum)))
            denominator = f32(denominator + probabilities[position])
        for position in range(seq_len):
            probabilities[position] = f32(probabilities[position] / denominator)
        for i in range(head_dim):
            accumulated = f32(0.0)
            for position in range(seq_len):
                vh = v[position, kv_head * head_dim:(kv_head + 1) * head_dim]
                accumulated = f32(accumulated + f32(probabilities[position] * vh[i]))
            output[head * head_dim + i] = accumulated
    return output


def causal_attention_prefix(pack: Pack, q: np.ndarray, k: np.ndarray,
                             v: np.ndarray) -> np.ndarray:
    """Compute each query while exposing only its causal K/V prefix."""
    output = np.empty_like(q, dtype=np.float32)
    for target in range(len(q)):
        output[target] = attention(pack, q[target], k[:target + 1], v[:target + 1])
    return output


def silu_product(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    output = np.empty_like(gate, dtype=np.float32)
    gate_flat = gate.reshape(-1)
    up_flat = up.reshape(-1)
    output_flat = output.reshape(-1)
    for i, value in enumerate(gate_flat):
        if value >= 0:
            z = f32(np.exp(f32(-value)))
            sigmoid = f32(f32(1.0) / f32(f32(1.0) + z))
        else:
            z = f32(np.exp(value))
            sigmoid = f32(z / f32(f32(1.0) + z))
        output_flat[i] = f32(f32(value * sigmoid) * up_flat[i])
    return output


def compare(name: str, actual: np.ndarray, reference: np.ndarray) -> dict:
    difference = np.abs(actual.astype(np.float32) - reference.astype(np.float32))
    return {
        "name": name,
        "count": int(difference.size),
        "max_abs": float(np.max(difference)),
        "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "over_0p01": int(np.count_nonzero(difference > 0.01)),
        "finite": bool(np.all(np.isfinite(actual))),
    }


def write_augmented_pack(pack: Pack, computed: list[np.ndarray],
                         full_prefill_output: np.ndarray, output: Path,
                         replace_original_references: bool = False) -> str:
    """Add host stage refs and the full causal-prefill output."""
    if pack.ref_count != len(REF_NAMES) or len(computed) != len(REF_NAMES):
        raise ValueError("augmentation requires the original 16-reference pack")
    if full_prefill_output.shape != (pack.seq_len, pack.hidden):
        raise ValueError("full-prefill output has unexpected shape")
    old_data_offset = pack.data_offset
    ref_dir_bytes = len(REFERENCE_TABLE_NAMES) * 24
    new_data_offset = (pack.ref_dir + ref_dir_bytes + 63) & ~63
    delta = new_data_offset - old_data_offset
    body = bytearray(pack.data[:old_data_offset])
    body.extend(bytes(delta))
    body.extend(pack.data[old_data_offset:])
    if len(body) != len(pack.data) + delta:
        raise AssertionError("unexpected pack relocation size")

    struct.pack_into(">I", body, 12, len(body))
    for header_offset in (48, 52, 56, 72):
        struct.pack_into(">I", body, header_offset,
                         struct.unpack_from(">I", body, header_offset)[0] + delta)
    if pack.input_state_offset:
        struct.pack_into(">I", body, 88, pack.input_state_offset + delta)
    struct.pack_into(">I", body, 68, len(REFERENCE_TABLE_NAMES))

    weight_count = len(pack.weights)
    for i in range(weight_count):
        entry = 128 + i * 32
        for field in (16, 20, 24):
            old = struct.unpack_from(">I", body, entry + field)[0]
            struct.pack_into(">I", body, entry + field, old + delta)

    for i in range(len(REF_NAMES)):
        entry = pack.ref_dir + i * 24
        old = struct.unpack_from(">I", body, entry + 12)[0]
        struct.pack_into(">I", body, entry + 12, old + delta)
    body[pack.ref_dir + len(REF_NAMES) * 24:
         pack.ref_dir + ref_dir_bytes] = bytes(
             ref_dir_bytes - len(REF_NAMES) * 24
         )

    if replace_original_references:
        for i, values in enumerate(computed):
            record = pack.ref_dir + i * 24
            offset = be_u32(body, record + 12)
            byte_count = be_u32(body, record + 16)
            raw = np.asarray(values, dtype="<f4").reshape(-1).tobytes(order="C")
            if len(raw) != byte_count:
                raise ValueError(f"host reference {i} does not fit its pack entry")
            body[offset:offset + byte_count] = raw

    for i, values in enumerate(computed):
        rows, cols, _, dtype = pack.reference_meta[i]
        offset = (len(body) + 15) & ~15
        body.extend(bytes(offset - len(body)))
        raw = np.asarray(values, dtype="<f4").reshape(-1).tobytes(order="C")
        body.extend(raw)
        record = pack.ref_dir + (len(REF_NAMES) + i) * 24
        struct.pack_into(">6I", body, record,
                         len(REF_NAMES) + i, rows, cols, offset, len(raw), dtype)

    full_prefill_offset = (len(body) + 15) & ~15
    body.extend(bytes(full_prefill_offset - len(body)))
    full_prefill_raw = np.asarray(
        full_prefill_output, dtype="<f4"
    ).reshape(-1).tobytes(order="C")
    body.extend(full_prefill_raw)
    full_prefill_record = pack.ref_dir + (2 * len(REF_NAMES)) * 24
    struct.pack_into(">6I", body, full_prefill_record,
                     2 * len(REF_NAMES), pack.seq_len, pack.hidden,
                     full_prefill_offset, len(full_prefill_raw), 1)

    struct.pack_into(">I", body, 12, len(body))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--augment-pack-output", type=Path,
                        help="write a pack with 16 additional host-oracle stage references")
    parser.add_argument("--replace-original-references", action="store_true",
                        help="replace initial references with host-oracle arrays in the augmented pack")
    parser.add_argument("--output-prefill-activations", type=Path,
                        help="save full host block output as little-endian FP32")
    args = parser.parse_args()
    pack = Pack(args.pack)
    p = pack
    embeddings = decode_embeddings(p)
    norm1 = rms_norm(embeddings, p.data, p.norm1_offset, p.rms_eps)
    qproj = project(p, 1, norm1)
    kproj = project(p, 2, norm1)
    vproj = project(p, 3, norm1)
    positions = list(range(p.seq_len))
    qrope = rotate_rope(qproj, positions, p.q_heads,
                        p.head_dim, p.rope_theta)
    krope = rotate_rope(kproj, list(range(p.seq_len)), p.kv_heads,
                        p.head_dim, p.rope_theta)
    context = causal_attention_prefix(p, qrope, krope, vproj)
    oproj = project(p, 4, context)
    residual = np.asarray(embeddings + oproj, dtype=np.float32)
    norm2 = rms_norm(residual, p.data, p.norm2_offset, p.rms_eps)
    gate = project(p, 5, norm2)
    up = project(p, 6, norm2)
    product = silu_product(gate, up)
    down = project(p, 7, product)
    block_output = np.asarray(residual + down, dtype=np.float32)
    target = p.target

    # Independently recompute the target query as the earlier one-position
    # block path did, so this comparison checks the causal full-prefix path.
    q_single = project(p, 1, norm1[target:target + 1])[0]
    q_single_rope = rotate_rope(
        q_single.reshape(1, -1), [target], p.q_heads,
        p.head_dim, p.rope_theta,
    )[0]
    context_single = attention(
        p, q_single_rope, krope[:target + 1], vproj[:target + 1]
    ).reshape(1, -1)
    o_single = project(p, 4, context_single)
    residual_single = np.asarray(
        embeddings[target:target + 1] + o_single, dtype=np.float32
    )
    norm2_single = rms_norm(
        residual_single, p.data, p.norm2_offset, p.rms_eps
    )
    gate_single = project(p, 5, norm2_single)
    up_single = project(p, 6, norm2_single)
    product_single = silu_product(gate_single, up_single)
    down_single = project(p, 7, product_single)
    block_output_single = np.asarray(
        residual_single + down_single, dtype=np.float32
    )[0]

    computed = [
        embeddings.reshape(-1), norm1.reshape(-1), qproj[target], qrope[target],
        krope.reshape(-1), vproj.reshape(-1), context[target], oproj[target],
        residual[target], norm2[target], gate[target], up[target],
        product[target], down[target], block_output_single, block_output[target],
    ]
    single_query_consistency = compare(
        "host_single_query_vs_full_prefill_target",
        block_output_single, block_output[target],
    )
    metrics = None
    if p.reference_mode == 0:
        metrics = [
            compare(name, value, reference)
            for name, value, reference in zip(REF_NAMES, computed, p.references)
        ]
    result = {
        "reference_impl": "Python/NumPy implementation with FP32 stage rounding and FP64 RMS accumulation; host libm transcendentals; same packed affine INT4 weights and per-vector INT16 RNE encoding as N64",
        "pack": str(args.pack.resolve()),
        "pack_bytes": p.total_bytes,
        "prompt_ids": p.token_ids,
        "target_position": p.target,
        "layer_index": p.layer_index,
        "reference_mode": "host_oracle_placeholders" if p.reference_mode else "loaded_mlx",
        "full_prefill_positions": p.seq_len,
        "full_prefill_output_shape": list(block_output.shape),
        "host_single_query_vs_full_prefill_target": single_query_consistency,
    }
    if metrics is not None:
        result["stage_metrics_vs_loaded_mlx_bf16"] = metrics
        result["max_abs_vs_single_query_loaded_mlx"] = metrics[14]["max_abs"]
        result["max_abs_vs_full_prefill_loaded_mlx"] = metrics[15]["max_abs"]
    else:
        result["stage_metrics_vs_loaded_mlx_bf16"] = None
        result["stage_metrics_note"] = (
            "Input pack contains placeholders that are replaced by this host "
            "oracle when the augmented pack is written."
        )
    if args.output_prefill_activations:
        activation_raw = np.asarray(block_output, dtype="<f4").tobytes(order="C")
        args.output_prefill_activations.parent.mkdir(parents=True, exist_ok=True)
        args.output_prefill_activations.write_bytes(activation_raw)
        result["host_prefill_activations"] = {
            "path": str(args.output_prefill_activations.resolve()),
            "shape": list(block_output.shape),
            "bytes": len(activation_raw),
            "sha256": hashlib.sha256(activation_raw).hexdigest(),
        }
    if args.augment_pack_output:
        result["augmented_pack"] = str(args.augment_pack_output.resolve())
        result["augmented_pack_sha256"] = write_augmented_pack(
            p, computed, block_output, args.augment_pack_output,
            args.replace_original_references,
        )
    elif args.replace_original_references:
        raise ValueError("--replace-original-references requires --augment-pack-output")
    output = json.dumps(result, indent=2) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
