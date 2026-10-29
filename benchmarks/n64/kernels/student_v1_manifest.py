"""HOST: fail-closed reader for the independent Student v1 artifact manifest.

This module intentionally uses only the Python standard library.  It never
imports the exporter, trainer, PyTorch, or model code.  The manifest describes
raw big-endian tensors; hashes bind each payload before its bytes are parsed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any


class ManifestError(ValueError):
    """The artifact is malformed or does not satisfy the v1 contract."""


_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=lambda value: (_ for _ in ()).throw(
                               ManifestError(f"non-finite JSON number: {value}")))
    except ManifestError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from exc
    if not isinstance(value, dict):
        raise ManifestError("manifest root must be an object")
    return value


def _integer(value: Any, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ManifestError(f"{label} must be an integer >= {minimum}")
    return value


def _shape(value: Any, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ManifestError(f"{label} must be a non-empty integer array")
    return tuple(_integer(n, f"{label}[{i}]") for i, n in enumerate(value))


def _payload(root: Path, relative: Any, expected_hash: Any, label: str) -> bytes:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ManifestError(f"{label} path must be relative")
    if not isinstance(expected_hash, str) or not _HEX_SHA256.fullmatch(expected_hash):
        raise ManifestError(f"{label} SHA-256 must be 64 lowercase hexadecimal characters")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ManifestError(f"{label} path escapes artifact directory") from exc
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read {label} payload: {exc}") from exc
    actual_hash = hashlib.sha256(data).hexdigest()
    if actual_hash != expected_hash:
        raise ManifestError(f"{label} SHA-256 mismatch")
    return data


def _code_at(data: bytes, rows: int, storage_cols: int, row: int, col: int) -> int:
    """Decode the kernel's 8x64 tiling and nibble order; return signed INT4."""
    tile = (col // 64) * (rows // 8) + row // 8
    pos = tile * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
    word = (data[pos] << 8) | data[pos + 1]
    return ((word >> (4 * (col % 4))) & 15) - 8


def _validate_q15(root: Path, tensor: dict[str, Any], logical: tuple[int, ...],
                  storage: tuple[int, ...]) -> None:
    if len(logical) != 2 or len(storage) != 2 or logical[0] != storage[0]:
        raise ManifestError("int4_q15 tensors require matching two-dimensional row counts")
    rows, logical_cols = logical
    storage_rows, storage_cols = storage
    if rows % 8 or storage_rows != rows or storage_cols != ((logical_cols + 63) // 64) * 64:
        raise ManifestError("int4_q15 dimensions do not match 8x64 tile padding")
    if tensor.get("code_layout") != "t64_8x64_be_word_low_nibble_first_v1":
        raise ManifestError("unsupported or missing INT4 code layout")
    if tensor.get("scale_layout") != "group_major_row_minor_v1":
        raise ManifestError("unsupported or missing Q0.15 scale layout")
    if tensor.get("code_endianness") != "big" or tensor.get("scale_endianness") != "big":
        raise ManifestError("INT4 codes and Q0.15 scales must be marked big-endian")
    if (tensor.get("scale_format") != "q15" or tensor.get("scale_source") != "fp32_tile_scale"
            or tensor.get("scale_conversion") != "RNE(scale32*32768)"
            or tensor.get("scale_denominator") != 32768 or tensor.get("scale_bridge") != "none"):
        raise ManifestError("Q0.15 scale metadata is not the direct binary32 path")
    if _integer(tensor.get("code_layout_version"), "code_layout_version") != 1:
        raise ManifestError("unsupported code layout version")
    if _integer(tensor.get("scale_layout_version"), "scale_layout_version") != 1:
        raise ManifestError("unsupported scale layout version")

    codes = _payload(root, tensor.get("code_file"), tensor.get("code_sha256"), "code")
    scales = _payload(root, tensor.get("scale_file"), tensor.get("scale_sha256"), "scale")
    groups = storage_cols // 64
    if len(codes) != rows * storage_cols // 2:
        raise ManifestError("INT4 code payload size does not match storage dimensions")
    row_tiles = rows // 8
    if len(scales) != groups * row_tiles * 2:
        raise ManifestError("Q0.15 scale payload size does not match storage dimensions")

    # The storage tail is explicit zero weight; the logical activation width
    # remains in the descriptor and is used for activation amax by Run 2.
    for row in range(rows):
        for col in range(logical_cols, storage_cols):
            if _code_at(codes, rows, storage_cols, row, col) != 0:
                raise ManifestError("nonzero code in padded input columns")
    for group in range(groups):
        for row_tile in range(row_tiles):
            scale_index = group * row_tiles + row_tile
            q15 = int.from_bytes(scales[2 * scale_index:2 * scale_index + 2], "big")
            if q15 > 32767:
                raise ManifestError("Q0.15 scale is outside [0,32767]")
            if q15 == 0:
                c0 = group * 64
                r0 = row_tile * 8
                if any(_code_at(codes, rows, storage_cols, row, c) != 0
                       for row in range(r0, r0 + 8) for c in range(c0, c0 + 64)):
                    raise ManifestError("nonzero INT4 tile has zero Q0.15 scale")


def _validate_engram(root: Path, tensor: dict[str, Any], logical: tuple[int, ...],
                     storage: tuple[int, ...]) -> None:
    if len(logical) != 2 or logical != storage:
        raise ManifestError("engram rows require an unpadded two-dimensional shape")
    rows, width = logical
    if width % 2:
        raise ManifestError("Engram INT4 row width must be even")
    if tensor.get("code_layout") != "row_major_high_nibble_first_v1":
        raise ManifestError("unsupported or missing Engram row code layout")
    if tensor.get("code_endianness") != "big" or tensor.get("scale_endianness") != "big":
        raise ManifestError("Engram codes and FP16 scales must be marked big-endian")
    if tensor.get("scale_format") != "fp16" or tensor.get("scale_bridge") != "none":
        raise ManifestError("Engram row scales must be direct FP16 values")
    codes = _payload(root, tensor.get("code_file"), tensor.get("code_sha256"), "Engram code")
    scales = _payload(root, tensor.get("scale_file"), tensor.get("scale_sha256"), "Engram scale")
    row_bytes = width // 2
    if len(codes) != rows * row_bytes or len(scales) != rows * 2:
        raise ManifestError("Engram payload size does not match row dimensions")
    for row in range(rows):
        row_codes = codes[row * row_bytes:(row + 1) * row_bytes]
        values = [n for byte in row_codes for n in (byte >> 4, byte & 15)]
        scale_bits = int.from_bytes(scales[2 * row:2 * row + 2], "big")
        scale = struct.unpack(">e", scales[2 * row:2 * row + 2])[0]
        if not math.isfinite(scale) or scale < 0.0 or scale > 65504.0:
            raise ManifestError("Engram FP16 row scale is non-finite or out of range")
        row_is_zero = all(n == 8 for n in values)
        if scale_bits == 0 and not row_is_zero:
            raise ManifestError("nonzero Engram code row has zero FP16 scale")
        if scale_bits != 0 and row_is_zero:
            raise ManifestError("all-zero Engram code row must use the positive-zero scale sentinel")


def _validate_fp32(root: Path, tensor: dict[str, Any], shape: tuple[int, ...]) -> None:
    if tensor.get("endianness") != "big":
        raise ManifestError("FP32 tensor must be marked big-endian")
    data = _payload(root, tensor.get("file"), tensor.get("sha256"), "FP32")
    count = math.prod(shape)
    if len(data) != count * 4:
        raise ManifestError("FP32 payload size does not match tensor shape")
    for offset in range(0, len(data), 4):
        bits = int.from_bytes(data[offset:offset + 4], "big")
        value = struct.unpack(">f", data[offset:offset + 4])[0]
        if not math.isfinite(value):
            raise ManifestError("FP32 tensor contains a non-finite value")
        if bits == 0x80000000:
            raise ManifestError("FP32 tensor contains non-canonical negative zero")


def read_manifest(path: str | Path) -> dict[str, Any]:
    """Validate the v1 manifest and every payload, then return the parsed object."""
    manifest_path = Path(path)
    root = manifest_path.parent.resolve()
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != "t64-student-artifact-v1":
        raise ManifestError("unsupported artifact manifest schema")
    if _integer(manifest.get("artifact_version"), "artifact_version") != 1:
        raise ManifestError("unsupported artifact version")
    if manifest.get("endianness") != "big":
        raise ManifestError("artifact endianness marker must be big")
    tensors = manifest.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ManifestError("manifest must contain a non-empty tensors array")
    seen: set[str] = set()
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise ManifestError("tensor descriptor must be an object")
        name = tensor.get("name")
        if not isinstance(name, str) or not name or name in seen:
            raise ManifestError("tensor names must be non-empty and unique")
        seen.add(name)
        kind = tensor.get("kind")
        if kind == "int4_q15":
            logical = _shape(tensor.get("logical_shape"), f"{name}.logical_shape")
            storage = _shape(tensor.get("storage_shape"), f"{name}.storage_shape")
            _validate_q15(root, tensor, logical, storage)
        elif kind == "engram_int4_fp16_rows":
            logical = _shape(tensor.get("logical_shape"), f"{name}.logical_shape")
            storage = _shape(tensor.get("storage_shape"), f"{name}.storage_shape")
            _validate_engram(root, tensor, logical, storage)
        elif kind == "fp32":
            _validate_fp32(root, tensor, _shape(tensor.get("shape"), f"{name}.shape"))
        else:
            raise ManifestError(f"unsupported tensor kind: {kind!r}")
    return manifest
