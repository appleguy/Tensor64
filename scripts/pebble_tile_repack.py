#!/usr/bin/env python3
"""Re-pack a canonical T64PBL01 archive into the RSP tile+plane layout.

Turn-08 deliverable #5: the RSP GEMV wants a 256 B low-nibble tile plus a
K-bit high plane per 8x64 tile, not the canonical row-major bit stream. This
script is the offline CPU re-packer. It makes no timing or hardware claim.

Layout (all integers big-endian, as the RSP kernel expects):

  For each quantized tensor, for each 64-column group g, for each 8-row block
  r8 (the last block may have nrows < 8):

    low tile   16 * nrows 16-bit words, order [j][lane]
               word(j,lane) = OR over k=0..3 of lo(j*4+k, lane) << (4*k)
               lo = (code + bias) & 15, bias = 8 / 16 / 32 for 4 / 5 / 6 bits
    high plane 5-bit: 16 * nrows nibbles, same [j][lane] order, packed two per
               byte (low nibble first); high bit = ((code+bias) >> 4) & 1
               6-bit: 16 * nrows bytes, same order; high 2 bits =
               ((code+bias) >> 4) & 3, packed as 4 codes per byte (2 bits each)
               4-bit: absent
    scales     nrows * 2 bytes, one big-endian FP16 per row (per-row-per-group)

  Bytes per row per group: 4-bit 34, 5-bit 42, 6-bit 50. Summed over the pack
  this equals the canonical code+scale bytes exactly (18,361,720 B for the
  adopted lambda=0.01 policy); a different total is a bug, not rounding.

The output is a T64TIL01 container with the same 80-byte header and 84-byte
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

MAGIC = b"T64TIL01"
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
            # low tile: [j][lane], 4 codes per 16-bit word
            words = np.zeros((16, nrows), dtype=np.uint16)
            for k in range(4):
                lo = (u[:, k::4] & 15).astype(np.uint16)  # [lane][j]
                words |= (lo.T << (4 * k))
            out += words.astype(">u2").tobytes()
            # high plane
            if bits == 5:
                nib = np.zeros((16, nrows), dtype=np.uint8)
                for k in range(4):
                    hi = ((u[:, k::4] >> 4) & 1).astype(np.uint8)
                    nib |= (hi.T << k)
                flat = nib.reshape(-1)
                packed = (flat[0::2] & 0xF) | ((flat[1::2] & 0xF) << 4)
                out += packed.astype(np.uint8).tobytes()
            elif bits == 6:
                hi = np.zeros((16, nrows), dtype=np.uint8)
                for k in range(4):
                    h2 = ((u[:, k::4] >> 4) & 3).astype(np.uint8)
                    hi |= (h2.T << (2 * k))
                out += hi.reshape(-1).astype(np.uint8).tobytes()
            elif bits != 4:
                raise ValueError(f"tile layout does not define {bits}-bit")
            # per-row scales
            out += scales[r8 * 8:r8 * 8 + nrows, g].astype(">f2").tobytes()
    return bytes(out)


def untile_tensor(data: bytes, rows: int, pad: int, bits: int, group: int):
    groups = pad // group
    codes = np.zeros((rows, pad), dtype=np.int64)
    scales = np.zeros((rows, groups), dtype=">f2")
    off = 0
    for g in range(groups):
        for r8 in range((rows + 7) // 8):
            nrows = min(8, rows - r8 * 8)
            words = np.frombuffer(data[off:off + 32 * nrows], dtype=">u2").reshape(16, nrows)
            off += 32 * nrows
            u = np.zeros((nrows, 64), dtype=np.int64)
            for k in range(4):
                u[:, k::4] = (words.T >> (4 * k)) & 15
            if bits == 5:
                packed = np.frombuffer(data[off:off + 8 * nrows], dtype=np.uint8)
                off += 8 * nrows
                nib = np.zeros(16 * nrows, dtype=np.uint8)
                nib[0::2] = packed & 0xF
                nib[1::2] = packed >> 4
                hi = nib.reshape(16, nrows)
                for k in range(4):
                    u[:, k::4] |= ((hi.T >> k) & 1) << 4
            elif bits == 6:
                hi = np.frombuffer(data[off:off + 16 * nrows], dtype=np.uint8).reshape(16, nrows)
                off += 16 * nrows
                for k in range(4):
                    u[:, k::4] |= ((hi.T >> (2 * k)) & 3) << 4
            elif bits != 4:
                raise ValueError(f"tile layout does not define {bits}-bit")
            scales[r8 * 8:r8 * 8 + nrows, g] = np.frombuffer(
                data[off:off + 2 * nrows], dtype=">f2")
            off += 2 * nrows
            codes[r8 * 8:r8 * 8 + nrows, g * group:(g + 1) * group] = u - (1 << (bits - 1))
    if off != len(data):
        raise ValueError(f"tile length {len(data)} != consumed {off}")
    return codes, scales


def repack(pack: Path, out: Path) -> dict:
    raw, h, entries = ref.read_pack(pack)
    table = bytearray()
    data = bytearray()
    manifest = {"schema": "t64.pebble.tilepack.v1", "source": str(pack),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "layout": "low4 tile + K-bit plane, [j][lane], per-row scales",
                "tensors": {}}
    for e in entries:
        entry = dict(e)
        if e["kind"] == 0:
            codes, scales = read_codes_scales(raw, h, e)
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
