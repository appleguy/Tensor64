#!/usr/bin/env python3
"""Generate block-mean centroid sidecar file for Falcon-H1-Tiny-90M tied vocab head.

Format: 32 centroids x 512 floats (little-endian float32), 65536 bytes total.
Each centroid is the mean dequantized embedding vector of a contiguous 1024-row slab.
"""
import argparse
import struct
import sys
from pathlib import Path
import numpy as np


def bf16_to_f32(val):
    return struct.unpack(">f", struct.pack(">I", (val & 0xFFFF) << 16))[0]


def main():
    parser = argparse.ArgumentParser(description="Generate vocab head centroids sidecar")
    parser.add_argument("--pack", type=Path, default=Path("data/falcon-h1-tiny-90m-g64.t64f"),
                        help="Path to .t64f pack file")
    parser.add_argument("--output", type=Path, default=Path("data/falcon_vocab_centroids.bin"),
                        help="Output path for centroids binary")
    args = parser.parse_args()

    if not args.pack.exists():
        # Try finding pack relative to repo root
        candidates = [
            args.pack,
            Path("../../data/falcon-h1-tiny-90m-g64.t64f"),
            Path("data/falcon-h1-tiny-90m-g64.t64f"),
            Path("../data/falcon-h1-tiny-90m-g64.t64f"),
        ]
        found = None
        for c in candidates:
            if c.exists():
                found = c
                break
        if not found:
            print(f"Error: pack not found: {args.pack}", file=sys.stderr)
            sys.exit(1)
        args.pack = found

    with args.pack.open("rb") as f:
        hdr = f.read(256)
        magic, ver, total, vocab, hidden = struct.unpack(">8sIIII", hdr[:24])
        if magic != b"T64FHM01":
            print(f"Error: bad pack magic: {magic}", file=sys.stderr)
            sys.exit(1)
        f.seek(256)
        rows, cols, slab_rows, slab_count, offset, slab_bytes, code_bytes, true_rows = struct.unpack(">8I", f.read(32))
        print(f"Vocab tensor: {rows}x{cols}, slab_rows={slab_rows}, slab_count={slab_count}, offset={offset}")

        f.seek(offset)
        raw = f.read(slab_count * slab_bytes)

    W = np.zeros((rows, cols), dtype=np.float32)
    groups = cols // 64
    for s in range(slab_count):
        slab_data = raw[s * slab_bytes : (s + 1) * slab_bytes]
        for r in range(slab_rows):
            row_idx = s * slab_rows + r
            for g in range(groups):
                meta_val, = struct.unpack(">I", slab_data[code_bytes + (g * slab_rows + r) * 4 : code_bytes + (g * slab_rows + r + 1) * 4])
                scale = bf16_to_f32(meta_val >> 16)
                bias = bf16_to_f32(meta_val & 0xFFFF)
                blk_start = g * slab_rows * 32 + (r >> 3) * 256
                blk = slab_data[blk_start : blk_start + 256]
                row_rem = r & 7
                for j in range(16):
                    lane_off = j * 16 + row_rem * 2
                    word = (blk[lane_off] << 8) | blk[lane_off + 1]
                    for k in range(4):
                        code = (word >> (4 * k)) & 0xF
                        W[row_idx, g * 64 + 4 * j + k] = scale * code + bias

    centroids = np.zeros((slab_count, cols), dtype=np.float32)
    for s in range(slab_count):
        centroids[s] = W[s * slab_rows : (s + 1) * slab_rows].mean(axis=0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    centroids.astype("<f4").tofile(args.output)
    print(f"Wrote {centroids.nbytes} bytes ({slab_count} x {cols} float32) to {args.output}")


if __name__ == "__main__":
    main()
