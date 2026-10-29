"""Generate a deterministic, synthetic Student v1 artifact for host fixtures."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path


def _f32(x: float) -> float:
    return struct.unpack(">f", struct.pack(">f", x))[0]


def _write_fp32(root: Path, name: str, shape: list[int], values: list[float]) -> dict:
    path = root / f"{name}.be32"
    payload = b"".join(struct.pack(">f", 0.0 if value == 0.0 else _f32(value))
                      for value in values)
    path.write_bytes(payload)
    return {"name": name, "kind": "fp32", "shape": shape,
            "file": path.name, "sha256": hashlib.sha256(payload).hexdigest(),
            "endianness": "big"}


def _signed_code(row: int, col: int, salt: int) -> int:
    return ((row * 13 + col * 7 + salt) % 7) - 3


def _write_q15(root: Path, name: str, rows: int, cols: int, salt: int) -> dict:
    storage_cols = ((cols + 63) // 64) * 64
    codes = bytearray(rows * storage_cols // 2)
    for row in range(rows):
        for col in range(storage_cols):
            code = _signed_code(row, col, salt) if col < cols else 0
            tile = (col // 64) * (rows // 8) + row // 8
            pos = tile * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
            word = (codes[pos] << 8) | codes[pos + 1]
            shift = 4 * (col % 4)
            word = (word & ~(15 << shift)) | ((code + 8) << shift)
            codes[pos] = (word >> 8) & 0xFF
            codes[pos + 1] = word & 0xFF

    groups = storage_cols // 64
    scales = bytearray(groups * (rows // 8) * 2)
    for group in range(groups):
        for row_tile in range(rows // 8):
            offset = (group * (rows // 8) + row_tile) * 2
            scales[offset:offset + 2] = (3277).to_bytes(2, "big")

    code_path = root / f"{name}.int4"
    scale_path = root / f"{name}.q15"
    code_path.write_bytes(codes)
    scale_path.write_bytes(scales)
    return {
        "name": name, "kind": "int4_q15",
        "logical_shape": [rows, cols], "storage_shape": [rows, storage_cols],
        "code_file": code_path.name, "code_sha256": hashlib.sha256(codes).hexdigest(),
        "scale_file": scale_path.name, "scale_sha256": hashlib.sha256(scales).hexdigest(),
        "code_layout": "t64_8x64_be_word_low_nibble_first_v1",
        "scale_layout": "group_major_row_minor_v1", "code_endianness": "big",
        "scale_endianness": "big", "scale_format": "q15",
        "scale_source": "fp32_tile_scale", "scale_conversion": "RNE(scale32*32768)",
        "scale_denominator": 32768, "scale_bridge": "none",
        "code_layout_version": 1, "scale_layout_version": 1,
    }


def write_artifact(root: str | Path) -> Path:
    """Write one 512-wide token and packed Q/K/V projections; return manifest path."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    width = 512
    embedding = [_f32(((i * 11 + token * 17) % 29 - 14) / 4096.0)
                 for token in range(4) for i in range(width)]
    gamma = [_f32(1.0 + ((i * 5) % 17 - 8) / 128.0) for i in range(width)]
    router_weights = [0.0] * (10 * width)
    for expert in range(1, 10):
        router_weights[expert * width] = _f32(expert / 256.0)
    tensors = [
        _write_fp32(root, "embedding_table", [4, width], embedding),
        _write_fp32(root, "attn_norm_gamma", [width], gamma),
        _write_q15(root, "q_proj", 512, width, 3),
        _write_q15(root, "k_proj", 128, width, 5),
        _write_q15(root, "v_proj", 128, width, 9),
        _write_fp32(root, "ffn_norm_gamma", [width], [1.0] * width),
        _write_fp32(root, "default_route_vector", [width], [0.0] * width),
        _write_fp32(root, "router_weights", [10, width], router_weights),
        _write_q15(root, "shared_gate_proj", 704, width, 13),
        _write_q15(root, "shared_up_proj", 704, width, 17),
        _write_q15(root, "shared_down_proj", width, 704, 19),
    ]
    expert_common = [
        _write_q15(root, "expert_common_gate_proj", 640, width, 23),
        _write_q15(root, "expert_common_up_proj", 640, width, 29),
        _write_q15(root, "expert_common_down_proj", width, 640, 31),
    ]
    for expert in range(10):
        for suffix, common in zip(("gate_proj", "up_proj", "down_proj"), expert_common):
            descriptor = dict(common)
            descriptor["name"] = f"expert_{expert}_{suffix}"
            tensors.append(descriptor)
    manifest = {
        "schema": "t64-student-artifact-v1", "artifact_version": 1,
        "endianness": "big", "fixture_label": "HOST / ANALYTIC / UNCLEAN synthetic",
        "graph": {"hidden_width": width, "query_heads": 8, "kv_heads": 2,
                  "head_width": 64, "visible_context": 256, "engram_v2": True},
        "tensors": tensors,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys

    print(write_artifact(sys.argv[1]))
