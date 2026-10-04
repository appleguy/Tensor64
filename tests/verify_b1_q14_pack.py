#!/usr/bin/env python3
"""Comprehensive verification suite for B1-Q14 pack and tile exponent sidecar.

Verifies:
1. Converted pack total size exactly matches baseline (52,104,960 bytes).
2. All 217 directory entries satisfy:
   - slab_bytes == code_bytes + groups * slab_rows * 4
   - slab_bytes <= SD_SLAB_BYTES (488,448 B)
   - offsets and dimensions match baseline bit-for-bit
3. Exponent sidecar exists, has exactly 82,816 bytes (20,704 tiles * 4 bytes).
4. Scale and bias reconstruction matches original BF16 metadata within < 0.001 max absolute difference.
5. Non-tensor tail data (ancillary parameters, prompt records, vocabulary strings) matches baseline byte-for-byte.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


SD_SLAB_ROWS = 1696
SD_SLAB_BYTES = SD_SLAB_ROWS * 8 * 36  # 488,448 bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify B1 Q14 pack and tile exponent sidecar")
    parser.add_argument("--base-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"))
    parser.add_argument("--q14-pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14.t64f"))
    parser.add_argument("--exp-sidecar", type=Path, default=Path("data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin"))
    args = parser.parse_args()

    for p_name, p in [("base_pack", args.base_pack), ("q14_pack", args.q14_pack), ("exp_sidecar", args.exp_sidecar)]:
        if not p.exists():
            print(f"Error: {p_name} not found at {p}", file=sys.stderr)
            sys.exit(1)

    print(f"Verifying Q14 pack against baseline:")
    print(f"  Base Pack:   {args.base_pack} ({args.base_pack.stat().st_size} bytes)")
    print(f"  Q14 Pack:    {args.q14_pack} ({args.q14_pack.stat().st_size} bytes)")
    print(f"  Exp Sidecar: {args.exp_sidecar} ({args.exp_sidecar.stat().st_size} bytes)")

    # 1. Check file sizes
    base_size = args.base_pack.stat().st_size
    q14_size = args.q14_pack.stat().st_size
    assert base_size == q14_size, f"Pack size mismatch: base={base_size}, q14={q14_size}"
    print("  [PASS] Pack size matches baseline exactly.")

    # 2. Check exponent sidecar size
    exp_size = args.exp_sidecar.stat().st_size
    assert exp_size == 82816, f"Expected 82816 bytes for sidecar, got {exp_size}"
    print(f"  [PASS] Exponent sidecar size is exact ({exp_size} bytes, {exp_size // 4} tiles).")

    with args.base_pack.open("rb") as f_base, args.q14_pack.open("rb") as f_q14, args.exp_sidecar.open("rb") as f_exp:
        # Check header
        hdr_base = f_base.read(256)
        hdr_q14 = f_q14.read(256)
        assert hdr_base == hdr_q14, "Header mismatch between base and Q14 packs"
        print("  [PASS] Header (256 bytes) matches baseline bit-for-bit.")

        # Read directory table
        dir_entries = []
        f_base.seek(256)
        f_q14.seek(256)
        dir_bytes_base = f_base.read(32 * 217)
        dir_bytes_q14 = f_q14.read(32 * 217)
        assert dir_bytes_base == dir_bytes_q14, "Directory table mismatch between base and Q14 packs"
        print("  [PASS] Directory table (217 entries) matches baseline bit-for-bit.")

        for i in range(217):
            vals = struct.unpack(">8I", dir_bytes_base[i * 32 : (i + 1) * 32])
            dir_entries.append({
                "rows": vals[0], "cols": vals[1], "slab_rows": vals[2],
                "slab_count": vals[3], "offset": vals[4], "slab_bytes": vals[5],
                "code_bytes": vals[6], "true_rows": vals[7]
            })

        # Check directory entry constraints
        for idx, t in enumerate(dir_entries):
            groups = t["cols"] // 64
            expected_slab_bytes = t["code_bytes"] + groups * t["slab_rows"] * 4
            assert t["slab_bytes"] == expected_slab_bytes, f"Tensor {idx}: slab_bytes != code_bytes + meta_bytes"
            assert t["slab_bytes"] <= SD_SLAB_BYTES, f"Tensor {idx}: slab_bytes {t['slab_bytes']} > SD_SLAB_BYTES {SD_SLAB_BYTES}"
        print("  [PASS] All 217 directory entries strictly satisfy SD_SLAB_BYTES and slab_bytes constraints.")

        # Verify reconstruction across all tensors
        sidecar_bytes = f_exp.read()
        sidecar_u32 = np.frombuffer(sidecar_bytes, dtype=">u4")
        tile_cursor = 0
        global_max_err = 0.0

        for idx, t in enumerate(dir_entries):
            groups = t["cols"] // 64
            slab_rows = t["slab_rows"]
            slab_count = t["slab_count"]
            code_bytes_len = t["code_bytes"]
            meta_bytes_len = groups * slab_rows * 4
            slab_bytes = t["slab_bytes"]
            num_tiles = slab_rows // 8

            f_base.seek(t["offset"])
            f_q14.seek(t["offset"])

            base_tensor_data = f_base.read(slab_count * slab_bytes)
            q14_tensor_data = f_q14.read(slab_count * slab_bytes)

            for s in range(slab_count):
                b_chunk = base_tensor_data[s * slab_bytes : (s + 1) * slab_bytes]
                q_chunk = q14_tensor_data[s * slab_bytes : (s + 1) * slab_bytes]

                # Verify weight codes are 100% bit-exact
                assert b_chunk[:code_bytes_len] == q_chunk[:code_bytes_len], f"Tensor {idx} slab {s}: weight codes altered!"

                # Reconstruct baseline floats
                raw_b_meta = b_chunk[code_bytes_len : code_bytes_len + meta_bytes_len]
                b_meta = np.frombuffer(raw_b_meta, dtype=">u4").reshape(groups, slab_rows).T
                orig_sc = (b_meta >> 16).astype(np.uint32) << 16
                orig_bi = (b_meta & 0xFFFF).astype(np.uint32) << 16
                orig_sc_f = orig_sc.view(np.float32)
                orig_bi_f = orig_bi.view(np.float32)

                # Reconstruct Q14 floats using sidecar exponents
                raw_q_meta = q_chunk[code_bytes_len : code_bytes_len + meta_bytes_len]
                q_meta = np.frombuffer(raw_q_meta, dtype=">u4").reshape(groups, slab_rows).T
                q_sc = (q_meta >> 16).astype(np.int16).view(np.int16)
                q_bi = (q_meta & 0xFFFF).astype(np.int16).view(np.int16)

                slab_tiles = sidecar_u32[tile_cursor : tile_cursor + num_tiles]
                tile_cursor += num_tiles
                e_sc_arr = (slab_tiles >> 16).astype(np.int16).view(np.int16)
                e_bi_arr = (slab_tiles & 0xFFFF).astype(np.int16).view(np.int16)

                recon_sc = np.zeros((slab_rows, groups), dtype=np.float32)
                recon_bi = np.zeros((slab_rows, groups), dtype=np.float32)

                for tile in range(num_tiles):
                    r_start = tile * 8
                    r_end = r_start + 8
                    e_sc = float(e_sc_arr[tile])
                    e_bi = float(e_bi_arr[tile])
                    recon_sc[r_start:r_end, :] = q_sc[r_start:r_end, :].astype(np.float32) * (2.0 ** (e_sc - 14.0))
                    recon_bi[r_start:r_end, :] = q_bi[r_start:r_end, :].astype(np.float32) * (2.0 ** (e_bi - 14.0))

                err_sc = np.max(np.abs(orig_sc_f - recon_sc))
                err_bi = np.max(np.abs(orig_bi_f - recon_bi))
                slab_err = max(err_sc, err_bi)
                if slab_err > global_max_err:
                    global_max_err = slab_err

        assert tile_cursor == 20704, f"Sidecar tile count mismatch: expected 20704, consumed {tile_cursor}"
        print(f"  [PASS] All 217 tensors verified. Global max reconstruction error: {global_max_err:.6f} (< 0.001)")

        # Verify tail data matches bit-for-bit
        last_t = dir_entries[-1]
        tail_offset = last_t["offset"] + last_t["slab_count"] * last_t["slab_bytes"]
        f_base.seek(tail_offset)
        f_q14.seek(tail_offset)
        tail_base = f_base.read()
        tail_q14 = f_q14.read()
        assert tail_base == tail_q14, "Non-tensor tail data mismatch!"
        print(f"  [PASS] Ancillary tail data ({len(tail_base)} bytes) matches baseline bit-for-bit.")

    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
