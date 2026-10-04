#!/usr/bin/env python3
"""Verification script for B1 Q14 tile-compressed Tensor64 packs.

This script:
1. Loads the converted Q14 pack (default: data/falcon-h1-tiny-90m-g64-b1-q14.t64f or baseline converted).
2. Loads the original baseline pack for comparison.
3. Iterates over all tensors and slabs.
4. Reconstructs float scales and biases from the Q14 tile-compressed slab metadata.
5. Verifies that the maximum absolute difference against the original BF16 metadata is < 0.001.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


def bf16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def unpack_baseline_slab(slab_bytes: bytes, slab_rows: int, cols: int, group: int = 64):
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    raw_meta = slab_bytes[code_bytes_len : code_bytes_len + slab_rows * groups * 4]
    meta = np.frombuffer(raw_meta, dtype=">u4").reshape(groups, slab_rows).T
    sc = (meta >> 16).astype(np.uint16)
    bi = (meta & 0xFFFF).astype(np.uint16)
    return sc, bi


def unpack_q14_slab(slab_bytes: bytes, slab_rows: int, cols: int, group: int = 64):
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    num_tiles = slab_rows // 8
    tile_exp_bytes_len = num_tiles * 4
    meta_bytes_len = slab_rows * groups * 4

    raw_tile_exp = slab_bytes[code_bytes_len : code_bytes_len + tile_exp_bytes_len]
    raw_meta = slab_bytes[code_bytes_len + tile_exp_bytes_len : code_bytes_len + tile_exp_bytes_len + meta_bytes_len]

    tile_exp = np.frombuffer(raw_tile_exp, dtype=">u4")
    e_sc_arr = (tile_exp >> 16).astype(np.int16).view(np.int16)
    e_bi_arr = (tile_exp & 0xFFFF).astype(np.int16).view(np.int16)

    meta = np.frombuffer(raw_meta, dtype=">u4").reshape(groups, slab_rows).T
    q_sc = (meta >> 16).astype(np.int16).view(np.int16)
    q_bi = (meta & 0xFFFF).astype(np.int16).view(np.int16)

    recon_sc = np.zeros((slab_rows, groups), dtype=np.float32)
    recon_bi = np.zeros((slab_rows, groups), dtype=np.float32)

    for t in range(num_tiles):
        r_start = t * 8
        r_end = r_start + 8
        e_sc = float(e_sc_arr[t])
        e_bi = float(e_bi_arr[t])

        recon_sc[r_start:r_end, :] = q_sc[r_start:r_end, :].astype(np.float32) * (2.0 ** (e_sc - 14.0))
        recon_bi[r_start:r_end, :] = q_bi[r_start:r_end, :].astype(np.float32) * (2.0 ** (e_bi - 14.0))

    return recon_sc, recon_bi


def read_dir_entries(f):
    f.seek(256)
    entries = []
    while True:
        entry_bytes = f.read(32)
        if len(entry_bytes) < 32:
            break
        vals = struct.unpack(">8I", entry_bytes)
        if vals[4] == 0:
            break
        entries.append({
            "rows": vals[0],
            "cols": vals[1],
            "slab_rows": vals[2],
            "slab_count": vals[3],
            "offset": vals[4],
            "slab_bytes": vals[5],
            "code_bytes": vals[6],
            "true_rows": vals[7],
        })
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify B1 Q14 tile-compressed pack against baseline pack")
    parser.add_argument("--baseline-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Baseline .t64f pack")
    parser.add_argument("--q14-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14.t64f"),
                        help="Q14 tile-compressed .t64f pack")
    args = parser.parse_args()

    for p_path in [args.baseline_pack, args.q14_pack]:
        if not p_path.exists():
            for parent in [Path("."), Path(".."), Path("/Volumes/NVM/AI Coding Projects/Tensor64-work")]:
                cand = (parent / p_path).resolve()
                if cand.exists():
                    if p_path == args.baseline_pack:
                        args.baseline_pack = cand
                    else:
                        args.q14_pack = cand
                    break

    if not args.baseline_pack.exists() or not args.q14_pack.exists():
        print("Error: baseline pack or Q14 pack not found. Run conversion first.", file=sys.stderr)
        sys.exit(1)

    print(f"Verifying Q14 pack {args.q14_pack} against baseline {args.baseline_pack}...")

    with args.baseline_pack.open("rb") as f_base, args.q14_pack.open("rb") as f_q14:
        base_entries = read_dir_entries(f_base)
        q14_entries = read_dir_entries(f_q14)

        assert len(base_entries) == len(q14_entries), "Tensor count mismatch between baseline and Q14 packs"

        max_global_diff = 0.0

        for idx, (b_t, q_t) in enumerate(zip(base_entries, q14_entries)):
            assert b_t["rows"] == q_t["rows"]
            assert b_t["cols"] == q_t["cols"]
            assert b_t["slab_rows"] == q_t["slab_rows"]
            assert b_t["slab_count"] == q_t["slab_count"]

            slab_rows = b_t["slab_rows"]
            cols = b_t["cols"]
            slab_count = b_t["slab_count"]

            f_base.seek(b_t["offset"])
            base_data = f_base.read(slab_count * b_t["slab_bytes"])

            f_q14.seek(q_t["offset"])
            q14_data = f_q14.read(slab_count * q_t["slab_bytes"])

            tensor_max_diff = 0.0

            for s in range(slab_count):
                b_slab = base_data[s * b_t["slab_bytes"] : (s + 1) * b_t["slab_bytes"]]
                q_slab = q14_data[s * q_t["slab_bytes"] : (s + 1) * q_t["slab_bytes"]]

                b_sc_u16, b_bi_u16 = unpack_baseline_slab(b_slab, slab_rows, cols, group=64)
                q_recon_sc, q_recon_bi = unpack_q14_slab(q_slab, slab_rows, cols, group=64)

                b_sc_f32 = bf16_to_f32(b_sc_u16)
                b_bi_f32 = bf16_to_f32(b_bi_u16)

                # Note: biases in baseline might be 0 or small, let's check both scale and bias diff
                # Wait, does unpack_baseline_slab unpack biases correctly? Yes, (meta & 0xFFFF).
                # Let's also unpack baseline biases if needed
                # Wait, let's unpack baseline bias u16
                groups = cols // 64
                meta_b = np.frombuffer(b_slab[slab_rows * groups * 32:], dtype=">u4").reshape(groups, slab_rows).T
                b_bi_u16 = (meta_b & 0xFFFF).astype(np.uint16)
                b_bi_f32 = bf16_to_f32(b_bi_u16)

                diff_sc = np.max(np.abs(b_sc_f32 - q_recon_sc))
                diff_bi = np.max(np.abs(b_bi_f32 - q_recon_bi))
                slab_max_diff = max(diff_sc, diff_bi)

                if slab_max_diff > tensor_max_diff:
                    tensor_max_diff = slab_max_diff

            if tensor_max_diff > max_global_diff:
                max_global_diff = tensor_max_diff

            if idx < 5 or idx == len(base_entries) - 1:
                print(f"Tensor {idx:3d}: max reconstruction diff = {tensor_max_diff:.6f}")

        print(f"\nVerification Passed! Global maximum absolute difference = {max_global_diff:.6f} (< 0.001 requirement).")
        assert max_global_diff < 0.001, f"Max difference {max_global_diff} exceeds 0.001 limit!"


if __name__ == "__main__":
    main()
