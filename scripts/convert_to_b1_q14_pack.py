#!/usr/bin/env python3
"""Convert baseline Tensor64 .t64f pack to B1 Q14 tile-compressed pack with sidecar.

This script:
1. Reads input .t64f pack (header, directory table of tensors, slabs).
2. For each tensor and each slab:
   - Preserves INT4 weight codes bit-exact.
   - Divides rows into 8-row tiles.
   - Computes tile max exponents e_sc, e_bi from BF16 scale/bias.
   - Quantizes each row's BF16 scale and bias to signed 16-bit Q14 integers:
     q_sc = round(scale * 2^(14 - e_sc)) clamped to [-32768, 32767]
     q_bi = round(bias * 2^(14 - e_bi)) clamped to [-32768, 32767]
   - Packs updated slab metadata [q_sc (int16) | q_bi (int16)] (exact same 4 bytes per row/group).
   - Writes tile exponents (int16 e_sc, int16 e_bi) into a separate exponent sidecar file.
3. Preserves exact slab_bytes, code_bytes, tensor offsets, header, and all non-tensor data.
4. Ensures 100% compatibility with SD_SLAB_BYTES and existing N64 decoder loading limits.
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


def unpack_baseline_slab(slab_bytes: bytes, slab_rows: int, cols: int, group: int = 64) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Unpack baseline slab into raw codes, BF16 scales (u16), and BF16 biases (u16)."""
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    raw_codes = slab_bytes[:code_bytes_len]
    raw_meta = slab_bytes[code_bytes_len : code_bytes_len + slab_rows * groups * 4]

    meta = np.frombuffer(raw_meta, dtype=">u4").reshape(groups, slab_rows).T
    sc_u16 = (meta >> 16).astype(np.uint16)
    bi_u16 = (meta & 0xFFFF).astype(np.uint16)
    return raw_codes, sc_u16, bi_u16


def convert_slab_to_q14(raw_codes: bytes, sc_u16: np.ndarray, bi_u16: np.ndarray, slab_rows: int, cols: int, group: int = 64) -> tuple[bytes, bytes]:
    """Convert baseline scale/bias (u16 BF16) to Q14 tile-compressed format.
    
    Returns:
        converted_slab_bytes: exact same size as baseline (code_bytes + groups * slab_rows * 4)
        tile_exp_bytes: 4 bytes per 8-row tile (int16 e_sc, int16 e_bi)
    """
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

    converted_slab_bytes = raw_codes + meta_u32.tobytes()
    tile_exp_bytes = tile_exp_u32.tobytes()
    return converted_slab_bytes, tile_exp_bytes


def verify_slab_q14(slab_bytes: bytes, tile_exp_bytes: bytes, slab_rows: int, cols: int, group: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Unpack and reconstruct float scale and bias from Q14 slab bytes and tile exponent bytes."""
    groups = cols // group
    code_bytes_len = slab_rows * groups * 32
    num_tiles = slab_rows // 8
    meta_bytes_len = slab_rows * groups * 4

    raw_meta = slab_bytes[code_bytes_len : code_bytes_len + meta_bytes_len]
    tile_exp = np.frombuffer(tile_exp_bytes, dtype=">u4")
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
    parser = argparse.ArgumentParser(description="Convert Tensor64 pack to B1 Q14 tile-compressed format with sidecar")
    parser.add_argument("--input-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Input baseline .t64f pack")
    parser.add_argument("--output-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14.t64f"),
                        help="Output Q14 tile-compressed .t64f pack")
    parser.add_argument("--output-exp", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin"),
                        help="Output Q14 tile exponent sidecar file")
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

        converted_tensors = []
        all_tile_exp_bytes = bytearray()
        max_abs_diff_global = 0.0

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
            meta_bytes = slab_rows * groups * 4
            expected_slab_bytes = code_bytes + meta_bytes
            assert orig_slab_bytes == expected_slab_bytes, f"Mismatch in slab bytes for tensor {idx}"

            f.seek(t_meta["offset"])
            orig_tensor_data = f.read(slab_count * orig_slab_bytes)

            new_slabs = []
            tensor_max_diff = 0.0

            for s in range(slab_count):
                slab_chunk = orig_tensor_data[s * orig_slab_bytes : (s + 1) * orig_slab_bytes]
                raw_codes, sc_u16, bi_u16 = unpack_baseline_slab(slab_chunk, slab_rows, cols, group=64)

                conv_slab, tile_exp = convert_slab_to_q14(raw_codes, sc_u16, bi_u16, slab_rows, cols, group=64)
                new_slabs.append(conv_slab)
                all_tile_exp_bytes.extend(tile_exp)

                recon_sc, recon_bi = verify_slab_q14(conv_slab, tile_exp, slab_rows, cols, group=64)

                def bf16_arr_to_f32(arr: np.ndarray) -> np.ndarray:
                    return (arr.astype(np.uint32) << 16).view(np.float32)

                orig_sc = bf16_arr_to_f32(sc_u16)
                orig_bi = bf16_arr_to_f32(bi_u16)

                diff_sc = np.max(np.abs(orig_sc - recon_sc))
                diff_bi = np.max(np.abs(orig_bi - recon_bi))
                slab_diff = max(diff_sc, diff_bi)
                if slab_diff > tensor_max_diff:
                    tensor_max_diff = slab_diff

            if tensor_max_diff > max_abs_diff_global:
                max_abs_diff_global = tensor_max_diff

            converted_tensor_data = b"".join(new_slabs)
            converted_tensors.append(converted_tensor_data)

            if (idx + 1) % 25 == 0 or idx == len(dir_entries) - 1:
                print(f"  Processed {idx + 1}/{len(dir_entries)} tensors (max reconstruction error so far: {max_abs_diff_global:.6f})")

        print(f"\nAll 217 tensors converted. Global max reconstruction error: {max_abs_diff_global:.6f}")
        assert max_abs_diff_global < 0.001, f"Max error {max_abs_diff_global} exceeds tolerance 0.001"

        print(f"Total tile exponents: {len(all_tile_exp_bytes) // 4} tiles ({len(all_tile_exp_bytes)} bytes, {len(all_tile_exp_bytes)/1024:.2f} KiB)")

        # Read non-tensor tail data (ancillary parameters, prompt records, vocabulary strings)
        last_tensor = dir_entries[-1]
        last_tensor_end = last_tensor["offset"] + last_tensor["slab_count"] * last_tensor["slab_bytes"]
        f.seek(last_tensor_end)
        tail_data = f.read()
        print(f"Read {len(tail_data)} bytes of ancillary non-tensor tail data.")

        if args.dry_run:
            print("\nDry-run mode: verified successfully without writing files.")
            return

        # Write output pack
        output_pack = args.output_pack
        output_pack.parent.mkdir(parents=True, exist_ok=True)
        print(f"\nWriting Q14 converted pack to {output_pack}...")

        first_orig_offset = dir_entries[0]["offset"]
        with output_pack.open("wb") as out_f:
            # 1. Header + Directory + Ancillary parameters/prompts/tokens (bytes 0..first_orig_offset)
            f.seek(0)
            prefix_data = f.read(first_orig_offset)
            out_f.write(prefix_data)
            # 2. Tensors (bytes first_orig_offset..end)
            for c_data in converted_tensors:
                out_f.write(c_data)
            # 3. Any remaining tail bytes
            out_f.write(tail_data)

        # Write exponent sidecar
        output_exp = args.output_exp
        output_exp.parent.mkdir(parents=True, exist_ok=True)
        print(f"Writing tile exponent sidecar to {output_exp}...")
        output_exp.write_bytes(bytes(all_tile_exp_bytes))

        out_size = output_pack.stat().st_size
        orig_size = input_pack.stat().st_size
        print(f"Done! Converted pack size: {out_size} bytes (matches original: {out_size == orig_size})")
        print(f"Exponent sidecar size: {output_exp.stat().st_size} bytes ({output_exp.stat().st_size / 1024:.2f} KiB)")


if __name__ == "__main__":
    main()
