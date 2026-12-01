#!/usr/bin/env python3
"""Re-pack a canonical T64PBL01 archive into the RSP tile+plane layout.

Turn-08 deliverable #5: the RSP GEMV wants a 256 B low-nibble tile plus a
K-bit high plane per 8x64 tile, not the canonical row-major bit stream. This
script is the offline CPU re-packer. It makes no timing or hardware claim.

Layout (all integers big-endian, as the RSP kernel expects):

  For each quantized tensor, for each 64-column group g, for each 8-row block
  r8 (the last block may have nrows < 8), rows are stored one after another
  (row-major inside the block, T64TIL02):

    row        16 low 16-bit words, then the high plane, then the scale
               word j = OR over k=0..3 of lo(4j+k) << (4*k)
               lo = (code + bias) & 15, bias = 8 / 16 / 32 for 4 / 5 / 6 bits
    high plane 5-bit: 8 bytes, byte b = nibble(2b) | nibble(2b+1) << 4,
               nibble n = high bits of cols 4n..4n+3
               6-bit: 16 bytes, byte j = 4 two-bit fields of cols 4j..4j+3
               4-bit: absent
    scale      2 bytes, one big-endian FP16 per row (per-row-per-group)

  Bytes per row per group: 4-bit 34, 5-bit 42, 6-bit 50. Summed over the pack
  this equals the canonical code+scale bytes exactly (18,361,720 B for the
  adopted lambda=0.01 policy); a different total is a bug, not rounding.

  T64TIL01 was the same tile with [j][lane] word order (one lqv = one j across
  eight rows).  T64TIL02 is row-major so one row's 16 halfwords are contiguous
  and a row loop needs two lqv, one or two llv and one lh.

The output is a T64TIL02 container with the same 80-byte header and 84-byte
table entries as T64PBL01. Quantized entries point at tile data and have
scale_off = scale_bytes = 0 (the scales are inside the tile). F32 entries are
copied unchanged. `flags` bit 0 = 1 marks the tile layout.

Usage:
  python3 scripts/pebble_tile_repack.py --pack pack.t64p --out pack.tiles.t64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_pebble_pack as bp  # noqa: E402
import pebble_pack_ref as ref  # noqa: E402

MAGIC = b"T64TIL02"
VERSION = 1
ALIGN = 16
ENTRY_BYTES = 84


def read_codes_scales(raw: bytes, h: dict, e: dict):
    rows, pad, bits = e["rows"], e["cols_padded"], e["bits"]
    groups = pad // h["group"]
    row_codes = (pad * bits + 7) // 8
    payload = raw[h["data_off"] + e["code_off"]:
                  h["data_off"] + e["code_off"] + e["code_bytes"]]
    codes = bp.unpack_nbits(payload, rows, pad, bits)
    scales = np.frombuffer(raw, dtype=">f2", count=e["scale_bytes"] // 2,
                           offset=h["data_off"] + e["scale_off"]).reshape(rows, groups)
    return codes, scales


def tile_tensor(codes: np.ndarray, scales: np.ndarray, bits: int, group: int) -> bytes:
    rows, pad = codes.shape
    groups = pad // group
    out = bytearray()
    for g in range(groups):
        for r8 in range((rows + 7) // 8):
            nrows = min(8, rows - r8 * 8)
            block = codes[r8 * 8:r8 * 8 + nrows, g * group:(g + 1) * group]
            u = block + (1 << (bits - 1))
            for lane in range(nrows):
                row = u[lane]
                words = np.zeros(16, dtype=np.uint16)
                for k in range(4):
                    words |= ((row[k::4] & 15).astype(np.uint16) << (4 * k))
                out += words.astype(">u2").tobytes()
                if bits == 5:
                    nib = np.zeros(16, dtype=np.uint8)
                    for k in range(4):
                        nib |= (((row[k::4] >> 4) & 1).astype(np.uint8) << k)
                    packed = (nib[0::2] & 0xF) | ((nib[1::2] & 0xF) << 4)
                    out += packed.astype(np.uint8).tobytes()
                elif bits == 6:
                    hi = np.zeros(16, dtype=np.uint8)
                    for k in range(4):
                        hi |= (((row[k::4] >> 4) & 3).astype(np.uint8) << (2 * k))
                    out += hi.astype(np.uint8).tobytes()
                elif bits != 4:
                    raise ValueError(f"tile layout does not define {bits}-bit")
                out += struct.pack(">e", float(scales[r8 * 8 + lane, g]))
    return bytes(out)


def untile_tensor(data: bytes, rows: int, pad: int, bits: int, group: int):
    groups = pad // group
    codes = np.zeros((rows, pad), dtype=np.int64)
    scales = np.zeros((rows, groups), dtype=">f2")
    off = 0
    for g in range(groups):
        for r8 in range((rows + 7) // 8):
            nrows = min(8, rows - r8 * 8)
            for lane in range(nrows):
                words = np.frombuffer(data[off:off + 32], dtype=">u2")
                off += 32
                u = np.zeros(64, dtype=np.int64)
                for k in range(4):
                    u[k::4] = (words >> (4 * k)) & 15
                if bits == 5:
                    packed = np.frombuffer(data[off:off + 8], dtype=np.uint8)
                    off += 8
                    nib = np.zeros(16, dtype=np.uint8)
                    nib[0::2] = packed & 0xF
                    nib[1::2] = packed >> 4
                    for k in range(4):
                        u[k::4] |= ((nib >> k) & 1) << 4
                elif bits == 6:
                    hi = np.frombuffer(data[off:off + 16], dtype=np.uint8)
                    off += 16
                    for k in range(4):
                        u[k::4] |= ((hi >> (2 * k)) & 3) << 4
                elif bits != 4:
                    raise ValueError(f"tile layout does not define {bits}-bit")
                scales[r8 * 8 + lane, g] = np.frombuffer(
                    data[off:off + 2], dtype=">f2")[0]
                off += 2
                codes[r8 * 8 + lane, g * group:(g + 1) * group] = u - (1 << (bits - 1))
    if off != len(data):
        raise ValueError(f"tile length {len(data)} != consumed {off}")
    return codes, scales


def repack(pack: Path, out: Path) -> dict:
    raw, h, entries = ref.read_pack(pack)
    table = bytearray()
    data = bytearray()
    manifest = {"schema": "t64.pebble.tilepack.v1", "source": str(pack),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "layout": "low4 tile + K-bit plane, row-major per 8-row block, per-row scales",
                "tensors": {}}
    for e in entries:
        entry = dict(e)
        if e["kind"] == 0:
            codes, scales = read_codes_scales(raw, h, e)
            ex = (scales.view(">u2") >> 10) & 0x1F
            if int(ex.min()) < 10:
                raise SystemExit(f"{e['name']}: scale exponent {int(ex.min())} < 10; "
                                 "the RSP Q15 path needs e >= 10")
            blob = tile_tensor(codes, scales, e["bits"], h["group"])
            back_codes, back_scales = untile_tensor(blob, e["rows"], e["cols_padded"],
                                                    e["bits"], h["group"])
            if not np.array_equal(codes, back_codes):
                raise SystemExit(f"{e['name']}: code roundtrip mismatch")
            if not np.array_equal(scales, back_scales):
                raise SystemExit(f"{e['name']}: scale roundtrip mismatch")
            while len(data) % ALIGN:
                data.append(0)
            entry.update(code_off=len(data), code_bytes=len(blob),
                         scale_off=0, scale_bytes=0)
            data += blob
            manifest["tensors"][e["name"]] = {
                "rows": e["rows"], "cols": e["cols"], "cols_padded": e["cols_padded"],
                "bits": e["bits"], "tile_bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest()}
        else:
            while len(data) % ALIGN:
                data.append(0)
            entry.update(f32_off=len(data))
            data += raw[h["data_off"] + e["f32_off"]:
                         h["data_off"] + e["f32_off"] + e["f32_bytes"]]
        table += entry["name"].encode("ascii").ljust(40, b"\0")
        table += struct.pack(">IIIIIIIIII", entry["rows"], entry["cols"],
                             entry["cols_padded"], entry["kind"], entry["code_off"],
                             entry["code_bytes"], entry["scale_off"], entry["scale_bytes"],
                             entry["f32_off"], entry["f32_bytes"])
        table += struct.pack(">I", entry["bits"])

    header_len = 80
    table_off = header_len
    data_off = table_off + len(table)
    while data_off % ALIGN:
        data_off += 1
    header = MAGIC + struct.pack(">I", VERSION)
    header += struct.pack(">10I", h["d_model"], h["d_inner"], h["d_state"], h["d_conv"],
                          h["mamba_headdim"], h["attn_heads"], h["mlp_hidden"],
                          h["vocab"], h["n_layers"], h["attn_mask"])
    header += struct.pack(">5I", len(entries), table_off, data_off, h["group"], 1)
    header += struct.pack(">I", 0)
    header += b"\0" * (header_len - len(header))
    blob = bytearray(header) + table + b"\0" * (data_off - header_len - len(table)) + data
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(blob))
    manifest["pack"] = {"path": str(out), "bytes": len(blob),
                        "sha256": hashlib.sha256(bytes(blob)).hexdigest(),
                        "tile_bytes": sum(v["tile_bytes"] for v in manifest["tensors"].values())}
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()
    manifest = repack(args.pack, args.out)
    mp = args.manifest or args.out.with_suffix(".manifest.json")
    mp.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"source    {args.pack} ({manifest['source_sha256'][:16]}…)")
    print(f"tile pack {args.out} ({manifest['pack']['bytes']:,} B)")
    print(f"sha256    {manifest['pack']['sha256']}")
    print(f"tiles     {manifest['pack']['tile_bytes']:,} B quantized")
    print(f"manifest  {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
