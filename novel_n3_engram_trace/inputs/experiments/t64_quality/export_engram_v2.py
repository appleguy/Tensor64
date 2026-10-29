#!/usr/bin/env python3
"""Deterministic exporter and CPU reference for Engram v2 tables (Deliverable 1).

Spec:
  - orders: (2, 3), heads: 4, d_head: 64, d_mem: 512, d_model: 512
  - rows: [98317, 163841] (8 tables total: 4 for order 2, 4 for order 3)
  - INT8 per-row quantization with FP16 per-row scale:
      qmax = 127.0
      scale = absmax / 127.0 (clamped min 1e-8)
      q_int8 = round(w / scale).clamp(-128, 127).to(int8)
      scale stored as 2-byte IEEE-754 half float (big-endian)
      row format: 64 bytes INT8 followed by 2 bytes FP16 scale = 66 bytes/row.
  - Deterministic header (256 bytes):
      magic "T64ENG02" (8 bytes), version=2, orders_count=2, heads=4, d_head=64,
      table_bits=8, row_bytes=66, total_tables=8, d_model=512, d_mem=512, scale=1/sqrt(512).
      Table info: num_rows and offset for each table.
      Packed weights: k_proj (512x512), v_proj (512x512), h_norm (512), k_norm (512), scale.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

_U32 = 0xFFFFFFFF
MAGIC = b"T64ENG02"
VERSION = 2
ORDERS = (2, 3)
ORDERS_COUNT = len(ORDERS)
HEADS = 4
D_HEAD = 64
TABLE_BITS = 8
ROW_BYTES = 66
TOTAL_TABLES = ORDERS_COUNT * HEADS
D_MODEL = 512
D_MEM = ORDERS_COUNT * HEADS * D_HEAD
HEADER_SIZE = 256
RMS_EPS = 1e-6

# Header binary struct format:
# 8s: magic ("T64ENG02")
# 7I: version, orders_count, heads, d_head, table_bits, row_bytes, total_tables
# 2I: d_model, d_mem
# f:  scale (float32)
# 4I: k_proj_offset, v_proj_offset, h_norm_offset, k_norm_offset
# 16I: 8 tables x (num_rows, offset)
# 2I: header_bytes, total_file_bytes
# 32s: payload_sha256
# 88s: reserved / padding to 256 bytes
HEADER_STRUCT = struct.Struct(">8s 7I 2I f 4I 16I 2I 32s 88s")
assert HEADER_STRUCT.size == HEADER_SIZE, f"Header size mismatch: {HEADER_STRUCT.size} != {HEADER_SIZE}"


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def hash_multipliers(order: int, head: int, seed: int = 0) -> Tuple[int, ...]:
    """Deterministic odd 32-bit multipliers (one per n-gram position) plus a final mixer."""
    base = _splitmix((seed << 16) ^ (order << 8) ^ head)
    out = []
    for i in range(order + 1):
        base = _splitmix(base + i)
        out.append((base & _U32) | 1)
    return tuple(out)


def engram_v2_hash(n: int, k: int, tokens: Sequence[int], num_rows: Optional[int] = None, seed: int = 0) -> int:
    """Integer hash matching _splitmix, hash_multipliers, and mixing in engram_v2_indices."""
    if len(tokens) != n:
        raise ValueError(f"Expected {n} tokens for order {n}, got {len(tokens)}")
    mult = hash_multipliers(n, k, seed)
    h = 0
    for j in range(n):
        h ^= (int(tokens[j]) * mult[j]) & _U32
    h = (h ^ (h >> 15)) & _U32
    h = (h * mult[n]) & _U32
    h = h ^ (h >> 13)
    h = h & _U32
    if num_rows is not None:
        return h % int(num_rows)
    return h


def quantize_table_int8(table_weights: np.ndarray) -> Tuple[bytes, np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization with FP16 per-row scale.

    Row format: 64 bytes INT8 followed by 2 bytes FP16 scale = 66 bytes/row.
    Scale stored as 2-byte IEEE-754 half float (big-endian).
    """
    if table_weights.ndim != 2 or table_weights.shape[1] != D_HEAD:
        raise ValueError(f"Expected shape (N, {D_HEAD}), got {table_weights.shape}")
    num_rows = table_weights.shape[0]
    w = table_weights.astype(np.float32)
    FP16_MIN_NORMAL = 6.103515625e-5
    absmax = np.abs(w).max(axis=-1)
    scales = np.maximum(absmax / 127.0, FP16_MIN_NORMAL).astype(np.float32)
    q_int8 = np.clip(np.round(w / scales[:, None]), -128, 127).astype(np.int8)

    row_buf = np.empty((num_rows, ROW_BYTES), dtype=np.uint8)
    row_buf[:, :D_HEAD] = q_int8.view(np.uint8)
    scales_f2 = scales.astype(">f2")
    row_buf[:, D_HEAD:ROW_BYTES] = scales_f2.view(np.uint8).reshape(num_rows, 2)

    return row_buf.tobytes(), q_int8, scales


def export_engram_v2(
    checkpoint_path: Union[str, Path],
    output_bin_path: Union[str, Path],
    expected_rows: Sequence[int] = (98317, 163841),
) -> Dict[str, Union[str, int, float, list]]:
    """Export Engram v2 tables and auxiliary weights to deterministic binary format."""
    checkpoint_path = Path(checkpoint_path)
    output_bin_path = Path(output_bin_path)
    output_bin_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # Verify table keys
    table_keys = [f"engram.tables.{i}" for i in range(TOTAL_TABLES)]
    for k in table_keys:
        if k not in sd:
            raise KeyError(f"Missing required engram table key: {k}")

    # Verify weight keys
    required_weights = [
        "engram.k_proj.weight",
        "engram.v_proj.weight",
        "engram.h_norm.weight",
        "engram.k_norm.weight",
    ]
    for k in required_weights:
        if k not in sd:
            raise KeyError(f"Missing required engram weight key: {k}")

    scale_val = float(1.0 / math.sqrt(D_MODEL))

    # Quantize tables
    table_blobs = []
    table_info_list = []
    current_offset = HEADER_SIZE

    table_rows_list = []
    for oi, n in enumerate(ORDERS):
        n_rows = expected_rows[oi]
        for k in range(HEADS):
            table_idx = oi * HEADS + k
            w_tensor = sd[f"engram.tables.{table_idx}"].float().numpy()
            if w_tensor.shape != (n_rows, D_HEAD):
                raise ValueError(
                    f"Table {table_idx} shape mismatch: expected ({n_rows}, {D_HEAD}), got {w_tensor.shape}"
                )
            blob, _, _ = quantize_table_int8(w_tensor)
            expected_blob_len = n_rows * ROW_BYTES
            if len(blob) != expected_blob_len:
                raise ValueError(f"Blob len mismatch: {len(blob)} != {expected_blob_len}")
            table_blobs.append(blob)
            table_info_list.extend([n_rows, current_offset])
            table_rows_list.append(n_rows)
            current_offset += expected_blob_len

    tables_payload = b"".join(table_blobs)

    # Pack projection and norm weights (big-endian FP32)
    k_proj_np = sd["engram.k_proj.weight"].float().numpy()
    v_proj_np = sd["engram.v_proj.weight"].float().numpy()
    h_norm_np = sd["engram.h_norm.weight"].float().numpy()
    k_norm_np = sd["engram.k_norm.weight"].float().numpy()

    if k_proj_np.shape != (D_MODEL, D_MEM):
        raise ValueError(f"k_proj shape mismatch: {k_proj_np.shape} != ({D_MODEL}, {D_MEM})")
    if v_proj_np.shape != (D_MODEL, D_MEM):
        raise ValueError(f"v_proj shape mismatch: {v_proj_np.shape} != ({D_MODEL}, {D_MEM})")
    if h_norm_np.shape != (D_MODEL,):
        raise ValueError(f"h_norm shape mismatch: {h_norm_np.shape} != ({D_MODEL},)")
    if k_norm_np.shape != (D_MODEL,):
        raise ValueError(f"k_norm shape mismatch: {k_norm_np.shape} != ({D_MODEL},)")

    k_proj_bytes = k_proj_np.astype(">f4").tobytes()
    v_proj_bytes = v_proj_np.astype(">f4").tobytes()
    h_norm_bytes = h_norm_np.astype(">f4").tobytes()
    k_norm_bytes = k_norm_np.astype(">f4").tobytes()

    k_proj_offset = current_offset
    v_proj_offset = k_proj_offset + len(k_proj_bytes)
    h_norm_offset = v_proj_offset + len(v_proj_bytes)
    k_norm_offset = h_norm_offset + len(h_norm_bytes)
    total_file_bytes = k_norm_offset + len(k_norm_bytes)

    # Compute SHA-256 over all payload data after header
    hasher = hashlib.sha256()
    hasher.update(tables_payload)
    hasher.update(k_proj_bytes)
    hasher.update(v_proj_bytes)
    hasher.update(h_norm_bytes)
    hasher.update(k_norm_bytes)
    payload_sha256 = hasher.digest()

    # Build header
    header_bytes_packed = HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        ORDERS_COUNT,
        HEADS,
        D_HEAD,
        TABLE_BITS,
        ROW_BYTES,
        TOTAL_TABLES,
        D_MODEL,
        D_MEM,
        scale_val,
        k_proj_offset,
        v_proj_offset,
        h_norm_offset,
        k_norm_offset,
        *table_info_list,
        HEADER_SIZE,
        total_file_bytes,
        payload_sha256,
        b"\x00" * 88,
    )
    if len(header_bytes_packed) != HEADER_SIZE:
        raise ValueError(f"Packed header size {len(header_bytes_packed)} != {HEADER_SIZE}")

    full_binary = (
        header_bytes_packed
        + tables_payload
        + k_proj_bytes
        + v_proj_bytes
        + h_norm_bytes
        + k_norm_bytes
    )
    if len(full_binary) != total_file_bytes:
        raise ValueError(f"Total binary size {len(full_binary)} != {total_file_bytes}")

    # Write binary atomically
    tmp_path = output_bin_path.with_suffix(".tmp")
    tmp_path.write_bytes(full_binary)
    tmp_path.replace(output_bin_path)

    full_sha256 = hashlib.sha256(full_binary).hexdigest()
    payload_sha256_hex = payload_sha256.hex()

    return {
        "output_bin_path": str(output_bin_path),
        "total_file_bytes": total_file_bytes,
        "tables_bytes": len(tables_payload),
        "weights_bytes": len(k_proj_bytes) + len(v_proj_bytes) + len(h_norm_bytes) + len(k_norm_bytes),
        "header_bytes": HEADER_SIZE,
        "total_file_sha256": full_sha256,
        "payload_sha256": payload_sha256_hex,
        "total_rows": sum(table_rows_list),
        "table_rows": table_rows_list,
        "scale": scale_val,
        "k_proj_offset": k_proj_offset,
        "v_proj_offset": v_proj_offset,
        "h_norm_offset": h_norm_offset,
        "k_norm_offset": k_norm_offset,
    }


class EngramV2CPUReference:
    """Pure CPU Reference for Engram v2: Table Lookup + FP16 Dequant + MatMul + RMSNorm + Gate."""

    def __init__(self, bin_path: Union[str, Path, bytes]):
        if isinstance(bin_path, (str, Path)):
            self.data = Path(bin_path).read_bytes()
        elif isinstance(bin_path, (bytes, bytearray)):
            self.data = bytes(bin_path)
        else:
            raise TypeError("Expected file path or bytes")

        if len(self.data) < HEADER_SIZE:
            raise ValueError(f"File too small for header: {len(self.data)} < {HEADER_SIZE}")

        unpacked = HEADER_STRUCT.unpack(self.data[:HEADER_SIZE])
        self.magic = unpacked[0]
        if self.magic != MAGIC:
            raise ValueError(f"Bad magic: {self.magic} != {MAGIC}")

        self.version = unpacked[1]
        self.orders_count = unpacked[2]
        self.heads = unpacked[3]
        self.d_head = unpacked[4]
        self.table_bits = unpacked[5]
        self.row_bytes = unpacked[6]
        self.total_tables = unpacked[7]
        self.d_model = unpacked[8]
        self.d_mem = unpacked[9]
        self.scale = unpacked[10]
        self.k_proj_offset = unpacked[11]
        self.v_proj_offset = unpacked[12]
        self.h_norm_offset = unpacked[13]
        self.k_norm_offset = unpacked[14]

        # 8 tables x (num_rows, offset)
        table_raw = unpacked[15:31]
        self.table_num_rows = [table_raw[i * 2] for i in range(TOTAL_TABLES)]
        self.table_offsets = [table_raw[i * 2 + 1] for i in range(TOTAL_TABLES)]

        self.header_bytes = unpacked[31]
        self.total_file_bytes = unpacked[32]
        self.payload_sha256 = unpacked[33]

        if len(self.data) != self.total_file_bytes:
            raise ValueError(f"File length {len(self.data)} != header total {self.total_file_bytes}")

        # Load projection and norm matrices (big-endian FP32)
        k_proj_len = self.d_model * self.d_mem * 4
        v_proj_len = self.d_model * self.d_mem * 4
        h_norm_len = self.d_model * 4
        k_norm_len = self.d_model * 4

        self.k_proj = (
            np.frombuffer(self.data[self.k_proj_offset : self.k_proj_offset + k_proj_len], dtype=">f4")
            .astype(np.float32)
            .reshape(self.d_model, self.d_mem)
        )
        self.v_proj = (
            np.frombuffer(self.data[self.v_proj_offset : self.v_proj_offset + v_proj_len], dtype=">f4")
            .astype(np.float32)
            .reshape(self.d_model, self.d_mem)
        )
        self.h_norm = (
            np.frombuffer(self.data[self.h_norm_offset : self.h_norm_offset + h_norm_len], dtype=">f4")
            .astype(np.float32)
        )
        self.k_norm = (
            np.frombuffer(self.data[self.k_norm_offset : self.k_norm_offset + k_norm_len], dtype=">f4")
            .astype(np.float32)
        )

    def compute_indices_for_position(
        self, tokens: Sequence[int], pos: int, sentinel: int = 8192
    ) -> List[int]:
        """Compute 8 table indices for a given position in a sequence of token IDs."""
        pad = max(ORDERS) - 1  # 2
        full_tokens = [sentinel] * pad + list(tokens)
        ctx_pos = pos + pad

        indices = []
        for oi, n in enumerate(ORDERS):
            for k in range(self.heads):
                gram = full_tokens[ctx_pos - (n - 1) : ctx_pos + 1]
                table_idx = oi * self.heads + k
                num_rows = self.table_num_rows[table_idx]
                idx = engram_v2_hash(n, k, gram, num_rows=num_rows)
                indices.append(idx)
        return indices

    def dequantize_row(self, table_idx: int, row_idx: int) -> np.ndarray:
        """Fetch and dequantize a single row from table_idx."""
        offset = self.table_offsets[table_idx] + row_idx * self.row_bytes
        raw_row = self.data[offset : offset + self.row_bytes]
        q_int8 = np.frombuffer(raw_row[: self.d_head], dtype=np.int8).astype(np.float32)
        scale = np.frombuffer(raw_row[self.d_head : self.row_bytes], dtype=">f2")[0].astype(np.float32)
        return q_int8 * scale

    def lookup_memory_vector(self, indices: Sequence[int]) -> np.ndarray:
        """Fetch all 8 rows and concatenate into memory vector e_t of size 512."""
        if len(indices) != TOTAL_TABLES:
            raise ValueError(f"Expected {TOTAL_TABLES} indices, got {len(indices)}")
        rows = [self.dequantize_row(i, idx) for i, idx in enumerate(indices)]
        return np.concatenate(rows, axis=0)

    @staticmethod
    def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
        """RMSNorm: x * rsqrt(mean(x^2) + eps) * weight."""
        xf = x.astype(np.float32)
        rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return (xf / rms) * weight

    @staticmethod
    def sigmoid(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return 1.0 / (1.0 + np.exp(-x))

    def forward_step(
        self, x: np.ndarray, tokens: Sequence[int], pos: int, sentinel: int = 8192
    ) -> Tuple[np.ndarray, float, List[int], np.ndarray]:
        """Perform forward step on CPU for single hidden state vector x (512,) at token pos.

        Returns:
            out_x: output vector (512,)
            gate: scalar gate value
            indices: 8 table lookup indices
            mem: concatenated dequantized memory vector (512,)
        """
        x_f = x.astype(np.float32)
        indices = self.compute_indices_for_position(tokens, pos, sentinel=sentinel)
        mem = self.lookup_memory_vector(indices)

        # Projections
        k = np.dot(self.k_proj, mem)
        v = np.dot(self.v_proj, mem)

        # RMSNorm
        h_normed = self.rms_norm(x_f, self.h_norm)
        k_normed = self.rms_norm(k, self.k_norm)

        # Gate computation
        dot = float(np.sum(h_normed * k_normed))
        gate = float(self.sigmoid(dot * self.scale))

        out_x = x_f + gate * v
        return out_x, gate, indices, mem


def main():
    parser = argparse.ArgumentParser(description="Export Engram v2 tables to deterministic binary pack.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/Volumes/NVM/Tensor64-Private/working/t64q1/checkpoints/L110/final.pt",
        help="Path to trained PyTorch checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin",
        help="Path to output binary file",
    )
    args = parser.parse_args()

    print(f"Exporting Engram v2 from {args.checkpoint} -> {args.output}...")
    res = export_engram_v2(args.checkpoint, args.output)
    print("Export Complete:")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
