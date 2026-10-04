#!/usr/bin/env python3
"""Convert baseline Tensor64 .t64f pack to B1 Q14 tile-compressed pack.

This script:
1. Reads input .t64f pack (header, directory table of tensors, slabs).
2. For each tensor and each slab:
   - Preserves INT4 weight codes bit-exact.
   - Divides rows into 8-row tiles.
   - Computes tile max exponents e_sc, e_bi from BF16 scale/bias.
   - Quantizes each row's BF16 scale and bias to signed 16-bit Q14 integers:
     q_sc = round(scale * 2^(14 - e_sc)) clamped to [-32768, 32767]
     q_bi = round(bias * 2^(14 - e_bi)) clamped to [-32768, 32767]
   - Stores tile exponents in a tile exponent table per slab.
   - Packs updated slab bytes.
3. Updates tensor directory entries (slab_bytes, tensor offsets).
4. Writes converted pack to output path (or performs dry-run verification).
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np


def bf16_to_f32(val: int) -> float:
    """Convert bfloat16 bit pattern (high 16 bits) to float32."""
    return struct.unpack(">f", struct.pack(">I", (val & 0xFFFF) << 16))[0]


def unpack_baseline_slab(slab_bytes: bytes, slab_rows: int, cols: int, group: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack baseline slab into codes, BF16 scales (u16), and BF16 biases (u16)."""
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    raw_codes = slab_bytes[:code_bytes_len]
    raw_meta = slab_bytes[code_bytes_len : code_bytes_len + slab_rows * groups * 4]

    meta = np.frombuffer(raw_meta, dtype=">u4").reshape(groups, slab_rows).T
    sc_u16 = (meta >> 16).astype(np.uint16)
    bi_u16 = (meta & 0xFFFF).astype(np.uint16)
    return raw_codes, sc_u16, bi_u16


def convert_slab_to_q14(raw_codes: bytes, sc_u16: np.ndarray, bi_u16: np.ndarray, slab_rows: int, cols: int, group: int = 64) -> bytes:
    """Convert baseline scale/bias (u16 BF16) to Q14 tile-compressed format."""
    groups = cols // group
    def bf16_arr_to_f32(arr: np.ndarray) -> np.ndarray:
        u32 = (arr.astype(np.uint32) << 16)
        return u32.view(np.float32)

    sc_f32 = bf16_arr_to_f32(sc_u16)
    bi_f32 = bf16_arr_to_f32(bi_u16)

    num_tiles = slab_rows // 8
    tile_exp_sc = np.zeros(num_tiles, dtype=np.int16)
    tile_exp_bi = np.zeros(num_tiles, dtype=np.int16)

    q_sc = np.zeros((slab_rows, groups), dtype=np.int16)
    q_bi = np.zeros((slab_rows, groups), dtype=np.int16)

    for t in range(num_tiles):
        r_start = t * 8
        r_end = r_start + 8
        tile_sc = sc_f32[r_start:r_end, :]
        tile_bi = bi_f32[r_start:r_end, :]

        abs_sc = np.abs(tile_sc)
        abs_bi = np.abs(tile_bi)

        if np.any(abs_sc > 0):
            e_sc = int(np.floor(np.log2(np.max(abs_sc[abs_sc > 0]))))
        else:
            e_sc = -15

        if np.any(abs_bi > 0):
            e_bi = int(np.floor(np.log2(np.max(abs_bi[abs_bi > 0]))))
        else:
            e_bi = -15

        e_sc = max(-32768, min(32767, e_sc))
        e_bi = max(-32768, min(32767, e_bi))

        tile_exp_sc[t] = np.int16(e_sc)
        tile_exp_bi[t] = np.int16(e_bi)

        factor_sc = 2.0 ** (14 - e_sc)
        factor_bi = 2.0 ** (14 - e_bi)

        q_sc_tile = np.clip(np.round(tile_sc * factor_sc), -32768, 32767).astype(np.int16)
        q_bi_tile = np.clip(np.round(tile_bi * factor_bi), -32768, 32767).astype(np.int16)

        q_sc[r_start:r_end, :] = q_sc_tile
        q_bi[r_start:r_end, :] = q_bi_tile

    tile_exp_u32 = ((tile_exp_sc.astype(np.uint32) & 0xFFFF) << 16 | (tile_exp_bi.astype(np.uint32) & 0xFFFF)).astype(">u4")
    meta_u32 = (((q_sc.astype(np.uint32) & 0xFFFF) << 16) | (q_bi.astype(np.uint32) & 0xFFFF)).T.astype(">u4")

    return raw_codes + tile_exp_u32.tobytes() + meta_u32.tobytes()


def verify_slab_q14(slab_bytes: bytes, slab_rows: int, cols: int, group: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Unpack and reconstruct float scale and bias from Q14 slab bytes."""
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    num_tiles = slab_rows // 8
    tile_exp_bytes_len = num_tiles * 4
    meta_bytes_len = slab_rows * groups * 4

    raw_codes = slab_bytes[:code_bytes_len]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Tensor64 pack to B1 Q14 tile-compressed format")
    parser.add_argument("--input-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Input baseline .t64f pack")
    parser.add_argument("--output-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14.t64f"),
                        help="Output Q14 tile-compressed .t64f pack")
    parser.add_argument("--dry-run", action="store_true",
                        help="Perform dry-run conversion and verification without writing output pack")
    args = parser.parse_args()

    input_pack = args.input_pack
    if not input_pack.exists():
        for p in [Path("."), Path(".."), Path("/Volumes/NVM/AI Coding Projects/Tensor64-work")]:
            cand = (p / input_pack).resolve()
            if cand.exists():
                input_pack = cand
                break
    if not input_pack.exists():
        print(f"Error: input pack not found at {args.input_pack}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading pack from {input_pack}...")
    with input_pack.open("rb") as f:
        header = f.read(256)
        magic, ver, total_bytes, vocab, hidden = struct.unpack(">8sIIII", header[:24])
        if magic != b"T64FHM01":
            raise ValueError(f"Invalid magic {magic!r}")

        f.seek(256)
        dir_entries = []
        while True:
            entry_bytes = f.read(32)
            if len(entry_bytes) < 32:
                break
            vals = struct.unpack(">8I", entry_bytes)
            if vals[4] == 0:
                break
            dir_entries.append({
                "rows": vals[0],
                "cols": vals[1],
                "slab_rows": vals[2],
                "slab_count": vals[3],
                "offset": vals[4],
                "slab_bytes": vals[5],
                "code_bytes": vals[6],
                "true_rows": vals[7],
            })

        print(f"Found {len(dir_entries)} tensors in directory.")

        new_dir_entries = []
        converted_tensors = []
        max_abs_diff_global = 0.0

        first_orig_offset = dir_entries[0]["offset"]
        current_offset = first_orig_offset

        for idx, t_meta in enumerate(dir_entries):
            rows = t_meta["rows"]
            cols = t_meta["cols"]
            slab_rows = t_meta["slab_rows"]
            slab_count = t_meta["slab_count"]
            code_bytes = t_meta["code_bytes"]
            true_rows = t_meta["true_rows"]
            orig_slab_bytes = t_meta["slab_bytes"]

            groups = cols // 64
            num_tiles = slab_rows // 8
            tile_exp_bytes = num_tiles * 4
            meta_bytes = slab_rows * groups * 4
            new_slab_bytes = code_bytes + tile_exp_bytes + meta_bytes

            f.seek(t_meta["offset"])
            orig_tensor_data = f.read(slab_count * orig_slab_bytes)

            new_slabs = []
            tensor_max_diff = 0.0

            for s in range(slab_count):
                slab_chunk = orig_tensor_data[s * orig_slab_bytes : (s + 1) * orig_slab_bytes]
                raw_codes, sc_u16, bi_u16 = unpack_baseline_slab(slab_chunk, slab_rows, cols, group=64)

                new_slab_chunk = convert_slab_to_q14(raw_codes, sc_u16, bi_u16, slab_rows, cols, group=64)
                assert len(new_slab_chunk) == new_slab_bytes

                recon_sc, recon_bi = verify_slab_q14(new_slab_chunk, slab_rows, cols, group=64)

                def bf16_arr_to_f32(arr):
                    return (arr.astype(np.uint32) << 16).view(np.float32)

                orig_sc_f32 = bf16_arr_to_f32(sc_u16)
                orig_bi_f32 = bf16_arr_to_f32(bi_u16)

                diff_sc = np.max(np.abs(orig_sc_f32 - recon_sc))
                diff_bi = np.max(np.abs(orig_bi_f32 - recon_bi))
                max_diff = max(diff_sc, diff_bi)
                if max_diff > tensor_max_diff:
                    tensor_max_diff = max_diff

                new_slabs.append(new_slab_chunk)

            if tensor_max_diff > max_abs_diff_global:
                max_abs_diff_global = tensor_max_diff

            new_tensor_data = b"".join(new_slabs)

            new_dir_entries.append({
                "rows": rows,
                "cols": cols,
                "slab_rows": slab_rows,
                "slab_count": slab_count,
                "offset": current_offset,
                "slab_bytes": new_slab_bytes,
                "code_bytes": code_bytes,
                "true_rows": true_rows,
            })

            converted_tensors.append(new_tensor_data)
            current_offset += len(new_tensor_data)

            if idx < 5 or idx == len(dir_entries) - 1:
                print(f"Tensor {idx:3d}: rows={rows}, cols={cols}, orig_slab_bytes={orig_slab_bytes}, new_slab_bytes={new_slab_bytes}, max_diff={tensor_max_diff:.6f}")

        print(f"\nGlobal maximum absolute scale/bias reconstruction error across all {len(dir_entries)} tensors: {max_abs_diff_global:.6f}")
        assert max_abs_diff_global < 0.001, f"Max error {max_abs_diff_global} exceeds 0.001 limit!"

        if args.dry_run:
            print("\nDry-run completed successfully! Verification passed (< 0.001 max absolute difference).")
            return

        output_pack = args.output_pack
        output_pack.parent.mkdir(parents=True, exist_ok=True)

        print(f"Writing converted pack to {output_pack}...")
        with output_pack.open("wb") as f_out:
            f_out.write(header)
            dir_bytes = bytearray()
            for entry in new_dir_entries:
                dir_bytes.extend(struct.pack(
                    ">8I",
                    entry["rows"],
                    entry["cols"],
                    entry["slab_rows"],
                    entry["slab_count"],
                    entry["offset"],
                    entry["slab_bytes"],
                    entry["code_bytes"],
                    entry["true_rows"]
                ))
            padding_len = first_orig_offset - (256 + len(dir_bytes))
            f_out.write(dir_bytes)
            f_out.write(b"\x00" * padding_len)

            for t_data in converted_tensors:
                f_out.write(t_data)

        print(f"Successfully wrote {output_pack.stat().st_size:,} bytes to {output_pack}")


if __name__ == "__main__":
    main()
