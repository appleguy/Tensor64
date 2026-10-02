#!/usr/bin/env python3
"""FP64 arithmetic replay for a packed SmolLM2 layer-probe fixture.

The input activation matrices, packed INT4 weights, affine parameters, and
per-projection INT16 activation quantization boundaries are read from the same
probe packs as the FP32 host oracle. This is a diagnostic high-precision host
reference, not a bit-exact N64 emulator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_smol_layer0_block import Pack  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_state(pack: Pack) -> np.ndarray:
    count = pack.seq_len * pack.hidden
    values = np.frombuffer(
        pack.data, dtype="<f4", count=count, offset=pack.input_state_offset
    )
    return values.reshape(pack.seq_len, pack.hidden).astype(np.float64)


def verify_shared_weights(left: Pack, right: Pack) -> None:
    scalar_fields = (
        "seq_len", "target", "hidden", "ffn", "q_heads", "kv_heads",
        "head_dim", "group", "layer_index", "rope_theta", "rms_eps",
    )
    for field in scalar_fields:
        if getattr(left, field) != getattr(right, field):
            raise ValueError(f"probe packs disagree on {field}")
    if len(left.weights) != len(right.weights):
        raise ValueError("probe packs contain different matrix counts")
    for index, (lhs, rhs) in enumerate(zip(left.weights, right.weights)):
        for field in ("rows", "cols", "groups", "signed"):
            if lhs[field] != rhs[field]:
                raise ValueError(f"matrix {index} disagrees on {field}")
        for field in ("codes", "scales", "biases"):
            if not np.array_equal(lhs[field], rhs[field]):
                raise ValueError(f"matrix {index} differs in {field}")
    width = left.hidden * 4
    if left.data[left.norm1_offset:left.norm1_offset + width] != right.data[right.norm1_offset:right.norm1_offset + width]:
        raise ValueError("probe packs differ in input RMSNorm weights")
    if left.data[left.norm2_offset:left.norm2_offset + width] != right.data[right.norm2_offset:right.norm2_offset + width]:
        raise ValueError("probe packs differ in post-attention RMSNorm weights")


def quantize_vector(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    maxima = np.max(np.abs(values), axis=1)
    scales = np.where(maxima == 0.0, 1.0, maxima / 32767.0)
    quantized = np.rint(values / scales[:, None])
    quantized = np.clip(quantized, -32767, 32767).astype(np.int16)
    return quantized, scales


def project(pack: Pack, matrix_id: int, values: np.ndarray) -> np.ndarray:
    matrix = pack.weights[matrix_id]
    rows, cols, groups = matrix["rows"], matrix["cols"], matrix["groups"]
    if values.ndim != 2 or values.shape[1] != cols:
        raise ValueError(f"matrix {matrix_id}: expected input width {cols}")
    quantized, activation_scales = quantize_vector(values)
    q_groups = quantized.reshape(len(values), groups, pack.group)
    output = np.zeros((len(values), rows), dtype=np.float64)
    for group in range(groups):
        codes = pack.matrix_group(matrix_id, group).astype(np.int64)
        group_q = q_groups[:, group, :].astype(np.int64)
        dots = group_q @ codes.T
        sums = np.sum(group_q, axis=1, dtype=np.int64)
        weight_scales = matrix["scales"][:, group].astype(np.float64)
        shifted_biases = (
            matrix["biases"][:, group].astype(np.float64) + 8.0 * weight_scales
        )
        group_term = (
            dots.astype(np.float64) * weight_scales[None, :]
            + sums.astype(np.float64)[:, None] * shifted_biases[None, :]
        )
        output += group_term * activation_scales[:, None]
    return output


def rms_norm(values: np.ndarray, pack: Pack, weight_offset: int) -> np.ndarray:
    gamma = np.frombuffer(
        pack.data, dtype="<f4", count=pack.hidden, offset=weight_offset
    ).astype(np.float64)
    mean_square = np.mean(values * values, axis=1, dtype=np.float64)
    inverse = 1.0 / np.sqrt(mean_square + float(pack.rms_eps))
    return (values * inverse[:, None]) * gamma[None, :]


def rotate_rope(values: np.ndarray, positions: range, heads: int,
                head_dim: int, theta: float) -> np.ndarray:
    output = values.reshape(len(values), heads, head_dim).copy()
    half = head_dim // 2
    pairs = np.arange(half, dtype=np.float64)
    inverse = np.power(theta, -2.0 * pairs / float(head_dim))
    for row, position in enumerate(positions):
        angles = float(position) * inverse
        cosine = np.cos(angles)
        sine = np.sin(angles)
        first = output[row, :, :half].copy()
        second = output[row, :, half:].copy()
        output[row, :, :half] = first * cosine - second * sine
        output[row, :, half:] = first * sine + second * cosine
    return output.reshape(len(values), heads * head_dim)


def causal_attention(pack: Pack, q: np.ndarray, k: np.ndarray,
                     v: np.ndarray) -> np.ndarray:
    output = np.empty_like(q)
    heads_per_kv = pack.q_heads // pack.kv_heads
    scale = 1.0 / math.sqrt(pack.head_dim)
    q_heads = q.reshape(pack.seq_len, pack.q_heads, pack.head_dim)
    k_heads = k.reshape(pack.seq_len, pack.kv_heads, pack.head_dim)
    v_heads = v.reshape(pack.seq_len, pack.kv_heads, pack.head_dim)
    out_heads = output.reshape(pack.seq_len, pack.q_heads, pack.head_dim)
    for head in range(pack.q_heads):
        kv_head = head // heads_per_kv
        for target in range(pack.seq_len):
            prefix_k = k_heads[:target + 1, kv_head]
            prefix_v = v_heads[:target + 1, kv_head]
            scores = (prefix_k @ q_heads[target, head]) * scale
            probabilities = np.exp(scores - np.max(scores))
            probabilities /= np.sum(probabilities, dtype=np.float64)
            out_heads[target, head] = probabilities @ prefix_v
    return output


def silu_product(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    sigmoid = np.empty_like(gate)
    positive = gate >= 0.0
    sigmoid[positive] = 1.0 / (1.0 + np.exp(-gate[positive]))
    exp_gate = np.exp(gate[~positive])
    sigmoid[~positive] = exp_gate / (1.0 + exp_gate)
    return (gate * sigmoid) * up


def run_layer(pack: Pack) -> np.ndarray:
    if pack.layer_index != 2:
        raise ValueError("this diagnostic runner is currently scoped to layer 2")
    x = input_state(pack)
    norm1 = rms_norm(x, pack, pack.norm1_offset)
    q = project(pack, 1, norm1)
    k = project(pack, 2, norm1)
    v = project(pack, 3, norm1)
    positions = range(pack.seq_len)
    q = rotate_rope(q, positions, pack.q_heads, pack.head_dim, float(pack.rope_theta))
    k = rotate_rope(k, positions, pack.kv_heads, pack.head_dim, float(pack.rope_theta))
    context = causal_attention(pack, q, k, v)
    residual = x + project(pack, 4, context)
    norm2 = rms_norm(residual, pack, pack.norm2_offset)
    gate = project(pack, 5, norm2)
    up = project(pack, 6, norm2)
    product = silu_product(gate, up)
    return residual + project(pack, 7, product)


def metrics(name: str, lhs: np.ndarray, rhs: np.ndarray,
            target: int, coordinates: list[tuple[int, int]]) -> dict:
    difference = lhs.astype(np.float64) - rhs.astype(np.float64)
    max_coordinate = np.unravel_index(int(np.argmax(np.abs(difference))), difference.shape)
    return {
        "name": name,
        "shape": list(difference.shape),
        "max_abs": float(np.max(np.abs(difference))),
        "max_abs_coordinate": [int(max_coordinate[0]), int(max_coordinate[1])],
        "rmse": float(np.sqrt(np.mean(difference * difference, dtype=np.float64))),
        "max_abs_at_target_position": float(np.max(np.abs(difference[target]))),
        "signed_differences": {
            f"p{position}_c{channel}": float(difference[position, channel])
            for position, channel in coordinates
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n64-input-pack", type=Path, required=True)
    parser.add_argument("--hostchain-input-pack", type=Path, required=True)
    parser.add_argument("--n64-layer2-output", type=Path, required=True)
    parser.add_argument("--fp32-host-from-n64", type=Path, required=True)
    parser.add_argument("--fp32-host-from-hostchain", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    pack_n64 = Pack(args.n64_input_pack)
    pack_host = Pack(args.hostchain_input_pack)
    verify_shared_weights(pack_n64, pack_host)
    output_n64_input = run_layer(pack_n64)
    output_host_input = run_layer(pack_host)
    if not np.all(np.isfinite(output_n64_input)) or not np.all(np.isfinite(output_host_input)):
        raise ValueError("FP64 replay produced non-finite outputs")
    elapsed = time.perf_counter() - started

    shape = (pack_n64.seq_len, pack_n64.hidden)
    def read_f32(path: Path) -> np.ndarray:
        data = np.fromfile(path, dtype="<f4")
        if data.size != shape[0] * shape[1] or not np.all(np.isfinite(data)):
            raise ValueError(f"{path}: malformed activation dump")
        return data.reshape(shape).astype(np.float64)

    n64_f32 = read_f32(args.n64_layer2_output)
    host_n64_f32 = read_f32(args.fp32_host_from_n64)
    host_chain_f32 = read_f32(args.fp32_host_from_hostchain)
    coordinates = [(25, 260), (25, 507)]
    target = pack_n64.target

    results = [
        metrics("fp64_path_difference_n64_input_minus_hostchain_input",
                output_n64_input, output_host_input, target, coordinates),
        metrics("fp32_path_difference_n64_input_minus_hostchain_input",
                host_n64_f32, host_chain_f32, target, coordinates),
        metrics("fp64_minus_fp32_host_from_n64_input",
                output_n64_input, host_n64_f32, target, coordinates),
        metrics("fp64_minus_fp32_host_from_hostchain_input",
                output_host_input, host_chain_f32, target, coordinates),
        metrics("n64_minus_fp64_host_from_same_n64_input",
                n64_f32, output_n64_input, target, coordinates),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("smol-layer2-fp64-host-from-n64-f32-input.bin", output_n64_input),
        ("smol-layer2-fp64-host-from-hostchain-f32-input.bin", output_host_input),
    ):
        np.asarray(values, dtype="<f8").tofile(args.output_dir / name)
    manifest = {
        "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "layer_index": 2,
        "arithmetic": "host FP64 throughout block arithmetic; input dumps and packed affine INT4 parameters originate as FP32; projection reductions use NumPy int64 matmul and FP64 accumulation",
        "activation_quantization": "per-vector symmetric INT16, max_abs/32767, ties-to-even, recomputed in FP64 at the same seven projection boundaries; codes and scales may therefore differ from the FP32/N64 paths",
        "shape": list(shape),
        "target_position": target,
        "coordinate_convention": "signed lhs-minus-rhs; p25/c260 and p25/c507 are interior causal-prefix coordinates; target-position max is reported separately",
        "input_packs": {
            "n64_layer1_input": {"path": str(args.n64_input_pack.resolve()), "sha256": sha256(args.n64_input_pack)},
            "hostchain_layer1_input": {"path": str(args.hostchain_input_pack.resolve()), "sha256": sha256(args.hostchain_input_pack)},
        },
        "shared_weight_contract": "all packed code, scale, bias, norm, and geometry arrays were checked equal before replay",
        "inputs_and_outputs": {
            "n64_layer2_output_sha256": sha256(args.n64_layer2_output),
            "fp32_host_from_n64_sha256": sha256(args.fp32_host_from_n64),
            "fp32_host_from_hostchain_sha256": sha256(args.fp32_host_from_hostchain),
        },
        "elapsed_wall_seconds": elapsed,
        "comparisons": results,
        "fp64_outputs": {
            "from_n64_input": str((args.output_dir / "smol-layer2-fp64-host-from-n64-f32-input.bin").resolve()),
            "from_hostchain_input": str((args.output_dir / "smol-layer2-fp64-host-from-hostchain-f32-input.bin").resolve()),
            "dtype": "little-endian float64",
        },
        "limitation": "This evaluates higher-precision host arithmetic on the same quantized model and exact input buffers. Quantization is recomputed at the same boundaries, and attention reductions use a different summation order; the replay does not isolate FP32 rounding alone. It is not a real-valued unquantized model reference or a physical-console result.",
    }
    json_path = args.output_dir / "smol-layer2-fp64-host-replay.json"
    json_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
