"""HOST-only Student v1 graph interpreter using the qualified Run 2 C kernels."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from student_v1_manifest import ManifestError, read_manifest
from student_v1_math import (MATH_VERSION, div_rn32, exp_rn32, f32,
                             pow_rn32, sincos_rn32)


class Mat(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_uint), ("cols", ctypes.c_uint),
                ("codes", ctypes.POINTER(ctypes.c_uint8)),
                ("scales", ctypes.POINTER(ctypes.c_uint8))]


class Quant(ctypes.Structure):
    _fields_ = [("act", ctypes.POINTER(ctypes.c_int16)),
                ("sums", ctypes.POINTER(ctypes.c_int32)),
                ("scale", ctypes.c_float), ("cols", ctypes.c_uint)]


def _load_library(path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.t64_rmsnorm.argtypes = [f32p, f32p, ctypes.c_uint, f32p]
    lib.t64_rmsnorm.restype = None
    lib.t64_quantize_act.argtypes = [f32p, ctypes.c_uint, ctypes.POINTER(Quant)]
    lib.t64_quantize_act.restype = ctypes.c_bool
    lib.t64_gemv_i4_q6_checked.argtypes = [ctypes.POINTER(Mat), ctypes.POINTER(Quant),
                                           ctypes.POINTER(ctypes.c_int32)]
    lib.t64_gemv_i4_q6_checked.restype = ctypes.c_int
    lib.t64_q6_epilogue.argtypes = [ctypes.c_int32, ctypes.c_float, f32p]
    lib.t64_q6_epilogue.restype = ctypes.c_bool
    return lib


def _fp32_bytes(data: bytes) -> list[float]:
    if len(data) % 4:
        raise ManifestError("FP32 tensor has an incomplete element")
    values = [item[0] for item in struct.iter_unpack(">f", data)]
    if not all(math.isfinite(v) for v in values):
        raise ManifestError("FP32 tensor contains a non-finite value")
    return [0.0 if v == 0.0 else v for v in values]


def _tensor_map(root: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tensors = manifest["tensors"]
    return {tensor["name"]: tensor for tensor in tensors}


def _read_tensor_bytes(root: Path, relative: str) -> bytes:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path.read_bytes()


def _hash_f32(values: list[float]) -> str:
    payload = b"".join(struct.pack(">f", 0.0 if x == 0.0 else x) for x in values)
    return hashlib.sha256(payload).hexdigest()


def run_embedding_norm_qkv(manifest_path: str | Path,
                           primitive_library: str | Path,
                           token_id: int = 0) -> dict[str, Any]:
    """Run one synthetic token through embedding, RMSNorm and Q/K/V projections."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    root = manifest_path.parent
    tensors = _tensor_map(root, manifest)
    lib = _load_library(primitive_library)

    embedding_tensor = tensors["embedding_table"]
    gamma_tensor = tensors["attn_norm_gamma"]
    embedding_table = _fp32_bytes(_read_tensor_bytes(root, embedding_tensor["file"]))
    gamma = _fp32_bytes(_read_tensor_bytes(root, gamma_tensor["file"]))
    rows, width = embedding_tensor["shape"]
    if width != 512 or len(embedding_table) != rows * width or len(gamma) != 512:
        raise ManifestError("Run 3a fixture requires a 512-wide embedding table and RMSNorm scale")
    if token_id < 0 or token_id >= rows:
        raise ManifestError("embedding token id is outside the synthetic table")
    embedding = embedding_table[token_id * width:(token_id + 1) * width]
    embedding_c = (ctypes.c_float * 512)(*embedding)
    gamma_c = (ctypes.c_float * 512)(*gamma)
    normalized_c = (ctypes.c_float * 512)()
    lib.t64_rmsnorm(embedding_c, gamma_c, 512, normalized_c)
    normalized = [0.0 if normalized_c[i] == 0.0 else float(normalized_c[i])
                  for i in range(512)]

    padded = 512
    activation = (ctypes.c_int16 * padded)()
    sums = (ctypes.c_int32 * (padded // 64))()
    quant = Quant(activation, sums, 0.0, 512)
    if not lib.t64_quantize_act(normalized_c, 512, ctypes.byref(quant)):
        raise ArithmeticError("qualified Run 2 activation quantizer rejected RMSNorm output")

    hashes = {"embedding": _hash_f32(embedding), "rmsnorm": _hash_f32(normalized)}
    outputs: dict[str, list[float]] = {"embedding": embedding, "rmsnorm": normalized}
    for name in ("q_proj", "k_proj", "v_proj"):
        tensor = tensors[name]
        code_bytes = _read_tensor_bytes(root, tensor["code_file"])
        scale_bytes = _read_tensor_bytes(root, tensor["scale_file"])
        code_buffer = ctypes.create_string_buffer(code_bytes)
        scale_buffer = ctypes.create_string_buffer(scale_bytes)
        rows, cols = tensor["logical_shape"]
        matrix = Mat(rows, cols,
                     ctypes.cast(code_buffer, ctypes.POINTER(ctypes.c_uint8)),
                     ctypes.cast(scale_buffer, ctypes.POINTER(ctypes.c_uint8)))
        scores = (ctypes.c_int32 * rows)()
        status = lib.t64_gemv_i4_q6_checked(ctypes.byref(matrix), ctypes.byref(quant), scores)
        if status != 0:
            raise ArithmeticError(f"qualified Run 2 Q6 GEMV rejected {name}: status {status}")
        result_c = (ctypes.c_float * rows)()
        for row in range(rows):
            result_row = ctypes.cast(
                ctypes.byref(result_c, row * ctypes.sizeof(ctypes.c_float)),
                ctypes.POINTER(ctypes.c_float))
            if not lib.t64_q6_epilogue(scores[row], quant.scale, result_row):
                raise ArithmeticError(f"qualified Run 2 Q6 epilogue rejected {name} row {row}")
        result = [0.0 if result_c[i] == 0.0 else float(result_c[i]) for i in range(rows)]
        outputs[name] = result
        hashes[name] = _hash_f32(result)

    return {"outputs": outputs, "sha256": hashes,
            "run2_math_version": "student-v1-host-libm-expf-1",
            "evidence": "HOST / ANALYTIC / UNCLEAN"}


class Binary32KVWindow:
    """Simple append-only CPU key/value oracle, bounded to 256 visible entries."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity != 256:
            raise ValueError("Student v1 visible window is fixed at 256 positions")
        self.capacity = capacity
        self._entries: list[tuple[int, list[float], list[float]]] = []

    def append(self, position: int, key: list[float], value: list[float]) -> None:
        if position != len(self._entries):
            raise ValueError("Run 3b wrapper accepts only the initial absolute-position prefix")
        if len(self._entries) >= self.capacity:
            raise OverflowError("Run 3b stops before absolute-position rollover (Run 4)")
        if len(key) != 128 or len(value) != 128:
            raise ValueError("grouped-query K/V state must contain two 64-wide heads")
        self._entries.append((position, list(key), list(value)))

    def visible(self, position: int) -> list[tuple[int, list[float], list[float]]]:
        if not self._entries or self._entries[-1][0] != position:
            raise ValueError("attention must follow an appended current key/value")
        return self._entries[max(0, len(self._entries) - self.capacity):]

    def __len__(self) -> int:
        return len(self._entries)


def _rope(vector: list[float], heads: int, position: int) -> list[float]:
    if len(vector) != heads * 64:
        raise ValueError("RoPE input must contain complete 64-wide heads")
    result = list(vector)
    for head in range(heads):
        base = head * 64
        for i in range(32):
            exponent = f32((2.0 * i) / 64.0)
            denominator = pow_rn32(10000.0, exponent)
            frequency = div_rn32(1.0, denominator)
            angle = f32(float(position) * frequency)
            sine, cosine = sincos_rn32(angle)
            left = vector[base + i]
            right = vector[base + i + 32]
            first = f32(f32(left * cosine) - f32(right * sine))
            second = f32(f32(right * cosine) + f32(left * sine))
            result[base + i] = 0.0 if first == 0.0 else first
            result[base + i + 32] = 0.0 if second == 0.0 else second
    return result


def run_attention_step(query: list[float], key: list[float], value: list[float],
                       position: int, state: Binary32KVWindow) -> dict[str, Any]:
    """One 8-query/2-KV-head GQA step over the visible binary32 prefix."""
    if len(query) != 512:
        raise ValueError("query must contain eight 64-wide heads")
    rotated_query = _rope(query, 8, position)
    rotated_key = _rope(key, 2, position)
    state.append(position, rotated_key, value)
    visible = state.visible(position)

    scores: list[float] = []
    probabilities: list[float] = []
    output: list[float] = []
    for query_head in range(8):
        kv_head = query_head // 4
        query_base = query_head * 64
        kv_base = kv_head * 64
        head_scores: list[float] = []
        for _, stored_key, _ in visible:
            dot = 0.0
            for feature in range(64):
                product = f32(rotated_query[query_base + feature]
                              * stored_key[kv_base + feature])
                dot = f32(dot + product)
            head_scores.append(f32(dot * 0.125))
        highest = max(head_scores)
        exps = [exp_rn32(f32(score - highest)) for score in head_scores]
        denominator = 0.0
        for term in exps:
            denominator = f32(denominator + term)
        head_probabilities = [div_rn32(term, denominator) for term in exps]
        scores.extend(head_scores)
        probabilities.extend(0.0 if p == 0.0 else p for p in head_probabilities)
        for feature in range(64):
            total = 0.0
            for visible_index, (_, _, stored_value) in enumerate(visible):
                product = f32(head_probabilities[visible_index]
                              * stored_value[kv_base + feature])
                total = f32(total + product)
            output.append(0.0 if total == 0.0 else total)

    return {
        "rope_query": rotated_query,
        "rope_key": rotated_key,
        "scores": scores,
        "probabilities": probabilities,
        "attention_output": output,
        "sha256": {
            "rope_query": _hash_f32(rotated_query),
            "rope_key": _hash_f32(rotated_key),
            "scores": _hash_f32(scores),
            "probabilities": _hash_f32(probabilities),
            "attention_output": _hash_f32(output),
        },
        "math_version": MATH_VERSION,
        "visible_positions": [entry[0] for entry in visible],
        "evidence": "HOST / ANALYTIC / UNCLEAN",
    }


def sha256_f32(values: list[float]) -> str:
    """Stable big-endian binary32 fixture hash helper."""
    return _hash_f32(values)
