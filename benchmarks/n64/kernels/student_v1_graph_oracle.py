"""Independent scalar oracle for the Run 3a synthetic fixture; never imports the interpreter."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path


def _f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _read_bound(root: Path, tensor: dict, file_key: str, hash_key: str) -> bytes:
    payload = (root / tensor[file_key]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != tensor[hash_key]:
        raise ValueError(f"synthetic artifact hash mismatch: {tensor['name']}")
    return payload


def _floats(payload: bytes) -> list[float]:
    result = [value[0] for value in struct.iter_unpack(">f", payload)]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("non-finite oracle input")
    return [0.0 if value == 0.0 else value for value in result]


def _decode_code(payload: bytes, rows: int, row: int, col: int) -> int:
    tile = (col // 64) * (rows // 8) + row // 8
    offset = tile * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
    pair = (payload[offset] << 8) | payload[offset + 1]
    return ((pair >> (4 * (col % 4))) & 15) - 8


def _rmsnorm(source: list[float], gamma: list[float]) -> list[float]:
    squares = 0.0
    for value in source:
        squares = _f32(squares + _f32(value * value))
    mean = _f32(squares / 512.0)
    denominator = _f32(mean + _f32(1.0e-6))
    inverse = _f32(1.0 / _f32(math.sqrt(denominator)))
    result = []
    for i, value in enumerate(source):
        scaled = _f32(value * inverse)
        answer = _f32(scaled * gamma[i])
        result.append(0.0 if answer == 0.0 else answer)
    return result


def _quantize(source: list[float]) -> tuple[list[int], float]:
    peak = 1.0e-8
    for value in source:
        peak = max(peak, abs(value))
    scale = _f32(peak / 8191.0)
    inverse = _f32(1.0 / scale)
    codes = []
    for value in source:
        product = _f32(value * inverse)
        code = round(product)
        codes.append(max(-8191, min(8191, code)))
    return codes, scale


def _project(source: list[float], tensor: dict, root: Path,
             activation: list[int], activation_scale: float) -> list[float]:
    codes = _read_bound(root, tensor, "code_file", "code_sha256")
    scales = _read_bound(root, tensor, "scale_file", "scale_sha256")
    rows, logical_cols = tensor["logical_shape"]
    storage_cols = tensor["storage_shape"][1]
    if logical_cols != len(activation) or storage_cols != logical_cols:
        raise ValueError("oracle synthetic fixture shape mismatch")
    groups = (logical_cols + 63) // 64
    result = []
    output_factor = _f32(activation_scale / 64.0)
    for row in range(rows):
        total = 0
        for group in range(groups):
            dot = 0
            first = group * 64
            last = min(logical_cols, first + 64)
            for col in range(first, last):
                dot += _decode_code(codes, rows, row, col) * activation[col]
            scale_offset = (group * (rows // 8) + row // 8) * 2
            scale_q15 = int.from_bytes(scales[scale_offset:scale_offset + 2], "big")
            total += (dot * scale_q15) // 512
        if not -(1 << 31) <= total < (1 << 31):
            raise OverflowError("Q6 score exceeds signed int32")
        value = _f32(float(total) * output_factor)
        result.append(0.0 if value == 0.0 else value)
    return result


def _hash(values: list[float]) -> str:
    content = b"".join(struct.pack(">f", 0.0 if value == 0.0 else value)
                       for value in values)
    return hashlib.sha256(content).hexdigest()


def _rope_oracle(values: list[float], heads: int, position: int) -> list[float]:
    result = list(values)
    for head in range(heads):
        offset = head * 64
        for i in range(32):
            exponent = _f32((2.0 * i) / 64.0)
            denominator = _f32(math.pow(10000.0, exponent))
            frequency = _f32(1.0 / denominator)
            angle = _f32(float(position) * frequency)
            sine = _f32(math.sin(angle))
            cosine = _f32(math.cos(angle))
            left = values[offset + i]
            right = values[offset + i + 32]
            result[offset + i] = _f32(_f32(left * cosine) - _f32(right * sine))
            result[offset + i + 32] = _f32(_f32(right * cosine) + _f32(left * sine))
    return [0.0 if value == 0.0 else value for value in result]


def evaluate_attention(manifest_path: str | Path, steps: int = 4) -> dict[str, str]:
    """Separate scalar reference for the first four binary32 GQA positions."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    width = tensors["embedding_table"]["shape"][1]
    rows = len(table) // width
    if not 1 <= steps <= min(rows, 4):
        raise ValueError("the analytic attention fixture covers one to four initial positions")
    state: list[tuple[list[float], list[float]]] = []
    hashes: dict[str, str] = {}
    for position in range(steps):
        embedding = table[position * width:(position + 1) * width]
        normalized = _rmsnorm(embedding, gamma)
        activation, activation_scale = _quantize(normalized)
        query = _project(normalized, tensors["q_proj"], root, activation, activation_scale)
        key = _project(normalized, tensors["k_proj"], root, activation, activation_scale)
        value = _project(normalized, tensors["v_proj"], root, activation, activation_scale)
        query = _rope_oracle(query, 8, position)
        key = _rope_oracle(key, 2, position)
        state.append((key, value))

        scores: list[float] = []
        probabilities: list[float] = []
        output: list[float] = []
        for query_head in range(8):
            kv_head = query_head // 4
            qb = query_head * 64
            kb = kv_head * 64
            head_scores = []
            for stored_key, _ in state:
                dot = 0.0
                for feature in range(64):
                    dot = _f32(dot + _f32(query[qb + feature] * stored_key[kb + feature]))
                head_scores.append(_f32(dot * 0.125))
            maximum = max(head_scores)
            exponentials = [_f32(math.exp(_f32(score - maximum))) for score in head_scores]
            denominator = 0.0
            for term in exponentials:
                denominator = _f32(denominator + term)
            head_probabilities = [_f32(term / denominator) for term in exponentials]
            scores.extend(head_scores)
            probabilities.extend(head_probabilities)
            for feature in range(64):
                total = 0.0
                for index, (_, stored_value) in enumerate(state):
                    total = _f32(total + _f32(head_probabilities[index]
                                              * stored_value[kb + feature]))
                output.append(total)
        hashes[f"pos{position}.rope_query"] = _hash(query)
        hashes[f"pos{position}.rope_key"] = _hash(key)
        hashes[f"pos{position}.scores"] = _hash(scores)
        hashes[f"pos{position}.probabilities"] = _hash(probabilities)
        hashes[f"pos{position}.attention_output"] = _hash(output)
    return hashes


def evaluate(manifest_path: str | Path, token_id: int = 0) -> dict[str, str]:
    """Compute literal-free scalar outputs from the synthetic serialized artifact."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = {tensor["name"]: tensor for tensor in manifest["tensors"]}
    embedding_table = _floats(_read_bound(root, tensors["embedding_table"], "file", "sha256"))
    _, width = tensors["embedding_table"]["shape"]
    rows = len(embedding_table) // width
    if token_id < 0 or token_id >= rows:
        raise ValueError("oracle token id is outside the synthetic table")
    embedding = embedding_table[token_id * width:(token_id + 1) * width]
    gamma = _floats(_read_bound(root, tensors["attn_norm_gamma"], "file", "sha256"))
    normalized = _rmsnorm(embedding, gamma)
    activation, scale = _quantize(normalized)
    outputs = {"embedding": embedding, "rmsnorm": normalized}
    for name in ("q_proj", "k_proj", "v_proj"):
        outputs[name] = _project(normalized, tensors[name], root, activation, scale)
    return {name: _hash(values) for name, values in outputs.items()}


if __name__ == "__main__":
    import sys

    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2))
