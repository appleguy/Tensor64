#!/usr/bin/env python3
"""Build a T64TIL03 plane-native, group-major variant of an existing T64PBL01 pack.

Why: the RSP tile GEMV wants one 8-row x 64-column block as 48 byte planes
(lane = row) so it can LPV a byte plane straight into a vector register.  The
adopted T64PBL01 pack stores each row's 64 codes packed across rows, so the
guest had to decode and re-encode every code before every RSP call (25.3 M
codes per token).  This script rewrites the quantized payload once, offline,
into group-major records:

    for g in groups:                # 64-column groups, group-major
        for b in blocks:            # 8-row blocks, rows padded up to 8
            record = 384 B block    # 48 byte planes (T64TIL03 field layout)
                   + 32 B scales    # 8 big-endian FP32 row scales

The scales ride in the same record on purpose: the guest then streams one
monotonic address range per token (block DMA and CPU scale read hit the same
line), and the RSP stage DMA copies the record whole.  The CPU build keeps
using the original pack; only PEBBLE_RSP=1 selects this one.

Container: identical T64PBL01 80-byte header and 84-byte tensor entries.
Header flag bit 3 (value 8) marks the plane-native record layout; the
per-tensor widths, rows, cols and cols_padded are unchanged.  For each
quantized tensor code_off/code_bytes describe the 384 B block sub-stream and
scale_off/scale_bytes the 32 B scale sub-stream, both interleaved with a
416-byte stride starting at code_off:
    block b of group g starts at code_off + (g*nblocks + b) * 416
    its scales start 384 bytes into the record.

Usage:
    pebble_til03_pack.py --src w6g64.t64p --out w6g64_til03.t64p [--check N]

Evidence class: HOST (byte-level round-trip check against the source pack).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"T64PBL01"
VERSION = 1
ALIGN = 16
HEADER = 80
NAME_MAX = 40
ENTRY = NAME_MAX + 44          # 84: name + 10 u32 + bits
FLAG_TIL03 = 8                 # header flag bit 3: group-major T64TIL03 records
BIAS = {4: 8, 5: 16, 6: 32}
NBYTES = {4: 32, 5: 40, 6: 48}
GROUP = 64
ROWS_PER_BLOCK = 8
RECORD = 8 * NBYTES[6] + 8 * 4   # 384 code bytes + 8 fp32 scales = 416


def be32(b: bytes, o: int) -> int:
    return struct.unpack_from(">I", b, o)[0]


def parse(blob: bytes):
    if blob[:8] != MAGIC:
        raise SystemExit(f"not a T64PBL01 pack: {blob[:8]!r}")
    if be32(blob, 8) != VERSION:
        raise SystemExit(f"unsupported version {be32(blob, 8)}")
    geom = struct.unpack_from(">10I", blob, 12)
    count, table_off, data_off, group, flags = struct.unpack_from(">5I", blob, 52)
    entries = []
    for i in range(count):
        o = table_off + i * ENTRY
        name = blob[o:o + NAME_MAX].split(b"\0", 1)[0].decode("ascii")
        f = struct.unpack_from(">10I", blob, o + NAME_MAX)
        bits = be32(blob, o + NAME_MAX + 40)
        keys = ("rows", "cols", "cols_padded", "kind", "code_off", "code_bytes",
                "scale_off", "scale_bytes", "f32_off", "f32_bytes")
        e = dict(zip(keys, f))
        e["name"] = name
        e["bits"] = bits
        entries.append(e)
    return dict(geom=geom, count=count, table_off=table_off, data_off=data_off,
                group=group, flags=flags, entries=entries)


def decode_codes(row: bytes, bits: int, n: int) -> np.ndarray:
    """Decode n signed codes from one T64PBL01 row (4/5/6-bit packings)."""
    out = np.zeros(n, dtype=np.int32)
    if bits == 6:
        for i in range(n):
            p = (i >> 2) * 3
            v = row[p] | (row[p + 1] << 8) | (row[p + 2] << 16)
            q = (v >> (6 * (i & 3))) & 0x3F
            out[i] = q - 64 if q & 0x20 else q
    elif bits == 5:
        for i in range(n):
            bit = i * 5
            v = row[bit >> 3] | (row[(bit >> 3) + 1] << 8)
            q = (v >> (bit & 7)) & 0x1F
            out[i] = q - 32 if q & 0x10 else q
    elif bits == 4:
        for i in range(n):
            byte = row[i >> 1]
            q = (byte >> 4) if (i & 1) else (byte & 0x0F)
            out[i] = q - 8 if q & 0x8 else q
    else:
        raise SystemExit(f"unsupported bits {bits}")
    return out


def plane_block(codes: np.ndarray, bias: int) -> bytes:
    """codes: int32 [8][64] signed.  Returns the 384-byte T64TIL03 code block."""
    u = (codes + bias).astype(np.uint32)
    if u.min() < 0 or u.max() > 63:
        raise SystemExit("code + bias out of range")
    out = bytearray(8 * NBYTES[6])
    for b in range(NBYTES[6]):
        q = b >> 4
        for r in range(8):
            v = int(u[r, b] & 0x3F)
            v |= int((u[r, 48 + (b & 15)] >> (2 * q)) & 3) << 6
            out[8 * b + r] = v
    return bytes(out)


def decode_plane_block(blob: bytes, bias: int) -> np.ndarray:
    """Inverse of plane_block; returns int32 [8][64] signed codes."""
    u = np.zeros((8, 64), dtype=np.int32)
    for b in range(NBYTES[6]):
        q = b >> 4
        for r in range(8):
            v = blob[8 * b + r]
            u[r, b] |= v & 0x3F
            u[r, 48 + (b & 15)] |= ((v >> 6) & 3) << (2 * q)
    return u - bias


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", type=int, default=64,
                    help="verify N random (tensor, group, block) round trips")
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    src = args.src.read_bytes()
    p = parse(src)
    if p["group"] != GROUP:
        raise SystemExit(f"group {p['group']} != {GROUP}")
    data = src[p["data_off"]:]

    table = bytearray()
    payload = bytearray()

    def align():
        while len(payload) % ALIGN:
            payload.append(0)

    stats = []
    for e in p["entries"]:
        if e["kind"] != 0:
            align()
            off = len(payload)
            blob = data[e["f32_off"]:e["f32_off"] + e["f32_bytes"]]
            if len(blob) != e["f32_bytes"]:
                raise SystemExit(f"{e['name']}: short f32 payload")
            payload += blob
            ne = dict(e, f32_off=off, code_off=0, code_bytes=0,
                      scale_off=0, scale_bytes=0)
        else:
            bits = e["bits"]
            if bits != 6:
                raise SystemExit(f"{e['name']}: only 6-bit tensors are supported")
            rows, pad = e["rows"], e["cols_padded"]
            groups = pad // GROUP
            nblocks = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
            row_codes = (pad * bits + 7) // 8
            row_scales = groups * 2
            codes = data[e["code_off"]:e["code_off"] + rows * row_codes]
            scales = data[e["scale_off"]:e["scale_off"] + rows * row_scales]
            if len(codes) != rows * row_codes or len(scales) != rows * row_scales:
                raise SystemExit(f"{e['name']}: short payload")
            bias = BIAS[bits]
            recs = bytearray()
            for g in range(groups):
                for b in range(nblocks):
                    block = np.zeros((8, GROUP), dtype=np.int32)
                    svals = [0.0] * 8
                    for r in range(8):
                        row = b * 8 + r
                        if row >= rows:
                            continue                 # padded row: u = 0, scale 0
                        raw = codes[row * row_codes + g * (GROUP * bits // 8):
                                    row * row_codes + (g + 1) * (GROUP * bits // 8)]
                        block[r] = decode_codes(raw, bits, GROUP)
                        o = row * row_scales + g * 2
                        svals[r] = float(np.frombuffer(scales[o:o + 2],
                                                       dtype=">f2")[0])
                    recs += plane_block(block, bias)
                    recs += struct.pack(">8f", *svals)
            align()
            off = len(payload)
            payload += recs
            nb = groups * nblocks
            ne = dict(e, code_off=off, code_bytes=nb * 384,
                      scale_off=off + 384, scale_bytes=nb * 32,
                      f32_off=0, f32_bytes=0)
            stats.append(dict(name=e["name"], bits=bits, rows=rows, cols=e["cols"],
                              groups=groups, blocks=nblocks,
                              code_bytes=ne["code_bytes"],
                              scale_bytes=ne["scale_bytes"],
                              records_bytes=nb * RECORD))
        nm = ne["name"].encode("ascii")
        if len(nm) > NAME_MAX:
            raise SystemExit(f"name too long: {ne['name']}")
        table += nm.ljust(NAME_MAX, b"\0")
        table += struct.pack(">10I", ne["rows"], ne["cols"], ne["cols_padded"],
                             ne["kind"], ne["code_off"], ne["code_bytes"],
                             ne["scale_off"], ne["scale_bytes"],
                             ne["f32_off"], ne["f32_bytes"])
        table += struct.pack(">I", ne["bits"])

    table_off = HEADER
    data_off = table_off + len(table)
    while data_off % ALIGN:
        data_off += 1

    flags = p["flags"] | FLAG_TIL03
    header = MAGIC + struct.pack(">I", VERSION)
    header += struct.pack(">10I", *p["geom"])
    header += struct.pack(">5I", p["count"], table_off, data_off, p["group"], flags)
    header += struct.pack(">I", 0)
    header += b"\0" * (HEADER - len(header))

    blob = header + table
    blob += b"\0" * (data_off - len(blob))
    blob += payload
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)

    # ---- round-trip check against the source pack -------------------------
    new = parse(blob)
    ndata = blob[new["data_off"]:]
    rng = np.random.default_rng(0x713)
    checked = 0
    quant = [e for e in new["entries"] if e["kind"] == 0]
    for _ in range(args.check):
        e = quant[int(rng.integers(len(quant)))]
        se = next(x for x in p["entries"] if x["name"] == e["name"])
        bits = e["bits"]
        rows, pad = e["rows"], e["cols_padded"]
        groups = pad // GROUP
        nblocks = (rows + 7) // 8
        g = int(rng.integers(groups))
        b = int(rng.integers(nblocks))
        i = g * nblocks + b
        rec = ndata[e["code_off"] + i * RECORD:
                    e["code_off"] + (i + 1) * RECORD]
        got = decode_plane_block(rec[:384], BIAS[bits])
        row_codes = (pad * bits + 7) // 8
        row_scales = groups * 2
        for r in range(8):
            row = b * 8 + r
            if row >= rows:
                assert not got[r].any()
                f = struct.unpack_from(">f", rec, 384 + 4 * r)[0]
                assert f == 0.0
                continue
            raw = data[se["code_off"] + row * row_codes + g * 48:
                       se["code_off"] + row * row_codes + (g + 1) * 48]
            want = decode_codes(raw, bits, GROUP)
            if not np.array_equal(got[r], want):
                raise SystemExit(f"round trip mismatch {e['name']} g{g} b{b} r{r}")
            o = se["scale_off"] + row * row_scales + g * 2
            want_s = float(np.frombuffer(data[o:o + 2], dtype=">f2")[0])
            got_s = struct.unpack_from(">f", rec, 384 + 4 * r)[0]
            if got_s != want_s:
                raise SystemExit(f"scale mismatch {e['name']} g{g} b{b} r{r}")
        checked += 1

    total_codes = sum(s["code_bytes"] for s in stats)
    total_scales = sum(s["scale_bytes"] for s in stats)
    total_records = sum(s["records_bytes"] for s in stats)
    manifest = dict(
        source=dict(path=str(args.src), bytes=len(src),
                    sha256=hashlib.sha256(src).hexdigest()),
        pack=dict(path=str(args.out), bytes=len(blob),
                  sha256=hashlib.sha256(blob).hexdigest(),
                  flags=flags, group=GROUP,
                  layout="T64TIL03 group-major interleaved records",
                  record_bytes=RECORD),
        tensors=stats, checked_blocks=checked,
        code_bytes=total_codes, scale_bytes=total_scales,
        payload_bytes=total_records)
    print(json.dumps(manifest, indent=2))
    if args.manifest:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
