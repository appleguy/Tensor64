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
                           primitive_library: str | Path) -> dict[str, Any]:
    """Run one synthetic token through embedding, RMSNorm and Q/K/V projections."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    root = manifest_path.parent
    tensors = _tensor_map(root, manifest)
    lib = _load_library(primitive_library)

    embedding_tensor = tensors["embedding_token_0"]
    gamma_tensor = tensors["attn_norm_gamma"]
    embedding = _fp32_bytes(_read_tensor_bytes(root, embedding_tensor["file"]))
    gamma = _fp32_bytes(_read_tensor_bytes(root, gamma_tensor["file"]))
    if len(embedding) != 512 or len(gamma) != 512:
        raise ManifestError("Run 3a fixture requires a 512-wide embedding and RMSNorm scale")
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


def sha256_f32(values: list[float]) -> str:
    """Stable big-endian binary32 fixture hash helper."""
    return _hash_f32(values)
