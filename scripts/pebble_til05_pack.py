#!/usr/bin/env python3
"""TIL03 five-bit pack -> TIL05 five-bit plane records, scales resident.

Source: T64PBL01 with header flag bit 3 (TIL03), group 64, 416-byte records
(384 B six-bit-layout planes + 8 big-endian FP32 row scales).  Five-bit codes
are stored in the low six bits with the sixth bit zero, so the TIL03 planes
decode to u = code + 16 in 0..31.

Output: same container, flags TIL04|EXACT_FIT|SCALES_RESIDENT, five-bit
record tensors only:

  full record   320 B code + separate 16 B scale = 336 B on disk equivalent
                40 byte planes x 8 rows.  Planes 0..39 carry u (0..31) of
                columns 0..39 in bits 0..4.  Columns 40..63 are split
                u = d0 + 8*d1 (d0 = u & 7, d1 = (u >> 3) & 3):
                  d0 of column 40+p        planes 0..23, bits 5..7
                  d1 of columns 40..55     planes 24..39, bits 5..6
                  d1 bit 0 of columns 56..63  planes 24..31, bit 7
                  d1 bit 1 of columns 56..63  planes 32..39, bit 7

  tail record   192 B code (24 planes) for up to 32 real columns.
                Columns 0..23: planes 0..23, bits 0..4.
                Column 24+j:   d0 in plane j, bits 5..7
                               d1 in plane 8+j, bits 5..6
                Planes 16..23 high bits are zero.

Scales are a contiguous per-tensor array in record order, 8 big-endian FP16
words per record, exactly as the guest's scale-resident preload expects.
Every FP32 source scale must round-trip through FP16 bit-exactly.

Usage:
  pebble_til05_pack.py --src w5g64_til03.t64p --out w5g64_til05_sr.t64p
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

MAGIC = b"T64PBL01"
VERSION = 1
ALIGN = 16
HEADER = 80
NAME_MAX = 40
ENTRY = NAME_MAX + 44
FLAG_TIL03 = 8
FLAG_TIL04 = 16
FLAG_EXACT_FIT = 32
FLAG_SCALES_RESIDENT = 64

GROUP = 64
ROWS_PER_BLOCK = 8
SRC_REC = 416
SRC_CODE = 384
SRC_SCALE = 32

REC = 336                    # full record: 320 code + 16 fp16 scales
CODE = 320
TAIL_REC = 208               # tail record: 192 code + 16 fp16 scales
TAIL_CODE = 192
TAIL_COLS = 32

BIAS = 16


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


def decode_src(rec: bytes) -> list[list[int]]:
    """Decode a TIL03 block's 64 columns to u = code + 16 (0..31)."""
    u = [[0] * GROUP for _ in range(ROWS_PER_BLOCK)]
    for q in range(48):
        for r in range(ROWS_PER_BLOCK):
            v = rec[8 * q + r]
            u[r][q] = v & 0x3F
            u[r][48 + (q & 15)] |= ((v >> 6) & 3) << (2 * (q >> 4))
    return u


def encode_full(u: list[list[int]]) -> bytes:
    out = bytearray(CODE)
    for r in range(ROWS_PER_BLOCK):
        for c in range(40):
            out[8 * c + r] = u[r][c] & 0x1F
        for p in range(24):
            out[8 * p + r] |= (u[r][40 + p] & 7) << 5
        for j in range(16):
            out[8 * (24 + j) + r] |= ((u[r][40 + j] >> 3) & 3) << 5
        for j in range(8):
            d1 = (u[r][56 + j] >> 3) & 3
            out[8 * (24 + j) + r] |= (d1 & 1) << 7
            out[8 * (32 + j) + r] |= ((d1 >> 1) & 1) << 7
    return bytes(out)


def decode_full(rec: bytes) -> list[list[int]]:
    u = [[0] * GROUP for _ in range(ROWS_PER_BLOCK)]
    for r in range(ROWS_PER_BLOCK):
        for c in range(40):
            u[r][c] = rec[8 * c + r] & 0x1F
        for p in range(24):
            u[r][40 + p] = (rec[8 * p + r] >> 5) & 7
        for j in range(16):
            u[r][40 + j] |= ((rec[8 * (24 + j) + r] >> 5) & 3) << 3
        for j in range(8):
            lo = (rec[8 * (24 + j) + r] >> 7) & 1
            hi = (rec[8 * (32 + j) + r] >> 7) & 1
            u[r][56 + j] |= lo << 3
            u[r][56 + j] |= hi << 4
    return u


def encode_tail(u: list[list[int]]) -> bytes:
    out = bytearray(TAIL_CODE)
    for r in range(ROWS_PER_BLOCK):
        for c in range(24):
            out[8 * c + r] = u[r][c] & 0x1F
        for j in range(8):
            out[8 * j + r] |= (u[r][24 + j] & 7) << 5
            out[8 * (8 + j) + r] |= ((u[r][24 + j] >> 3) & 3) << 5
    return bytes(out)


def decode_tail(rec: bytes) -> list[list[int]]:
    u = [[0] * GROUP for _ in range(ROWS_PER_BLOCK)]
    for r in range(ROWS_PER_BLOCK):
        for c in range(24):
            u[r][c] = rec[8 * c + r] & 0x1F
        for j in range(8):
            u[r][24 + j] = ((rec[8 * j + r] >> 5) & 7) | \
                           (((rec[8 * (8 + j) + r] >> 5) & 3) << 3)
    return u


def f16_be(x: float) -> bytes:
    h = struct.pack(">e", x)
    back = struct.unpack(">e", h)[0]
    if struct.pack(">f", back) != struct.pack(">f", x):
        raise SystemExit(f"scale not FP16-exact: {x!r} -> {back!r}")
    return h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    src = args.src.read_bytes()
    p = parse(src)
    if p["group"] != GROUP:
        raise SystemExit(f"group {p['group']} != {GROUP}")
    if not (p["flags"] & FLAG_TIL03):
        raise SystemExit("source pack is not T64TIL03 (flag bit 3 clear)")
    data = src[p["data_off"]:]

    table = bytearray()
    payload = bytearray()
    stats = []
    full_records = 0
    tail_records = 0

    def align():
        while len(payload) % ALIGN:
            payload.append(0)

    pending = []   # (entry, codes, scales) in table order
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
            pending.append((ne, b"", b""))
        else:
            if e["bits"] != 5:
                raise SystemExit(f"{e['name']}: only 5-bit tensors are supported")
            rows, cols, pad = e["rows"], e["cols"], e["cols_padded"]
            groups = pad // GROUP
            nblocks = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
            short = cols < pad
            tail_cols = cols - (groups - 1) * GROUP if short else GROUP
            if short and not (1 <= tail_cols <= TAIL_COLS):
                raise SystemExit(f"{e['name']}: tail cols {tail_cols} > {TAIL_COLS}")
            codes = bytearray()
            scales = bytearray()
            for g in range(groups):
                tail = short and g == groups - 1
                for b in range(nblocks):
                    i = g * nblocks + b
                    rec = data[e["code_off"] + i * SRC_REC:
                               e["code_off"] + (i + 1) * SRC_REC]
                    if len(rec) != SRC_REC:
                        raise SystemExit(f"{e['name']}: short record {i}")
                    u = decode_src(rec)
                    codes += encode_tail(u) if tail else encode_full(u)
                    for r in range(ROWS_PER_BLOCK):
                        x = struct.unpack_from(">f", rec, SRC_CODE + 4 * r)[0]
                        scales += f16_be(x)
                    if tail:
                        tail_records += 1
                    else:
                        full_records += 1
            align()
            off = len(payload)
            payload += codes
            if len(payload) % ALIGN:
                raise SystemExit(f"{e['name']}: code stream breaks 16-byte alignment")
            ne = dict(e, code_off=off, code_bytes=len(codes),
                      scale_off=0, scale_bytes=len(scales),
                      f32_off=0, f32_bytes=0)
            pending.append((ne, codes, scales))

    # All scale arrays go in one contiguous region after every code stream: the
    # guest preloads a single [min scale_off, max scale_off) span.
    for ne, codes, scales in pending:
        if not scales:
            continue
        align()
        ne["scale_off"] = len(payload)
        payload += scales

    for ne, codes, scales in pending:
        nm = ne["name"].encode("ascii")
        if len(nm) > NAME_MAX:
            raise SystemExit(f"name too long: {ne['name']}")
        table += nm.ljust(NAME_MAX, b"\0")
        table += struct.pack(">10I", ne["rows"], ne["cols"], ne["cols_padded"],
                             ne["kind"], ne["code_off"], ne["code_bytes"],
                             ne["scale_off"], ne["scale_bytes"],
                             ne["f32_off"], ne["f32_bytes"])
        table += struct.pack(">I", ne["bits"])
        stats.append(dict(name=ne["name"], rows=ne["rows"], cols=ne["cols"],
                          groups=ne["cols_padded"] // GROUP,
                          blocks=(ne["rows"] + 7) // 8,
                          code_bytes=ne["code_bytes"],
                          scale_bytes=ne["scale_bytes"]))

    table_off = HEADER
    data_off = table_off + len(table)
    while data_off % ALIGN:
        data_off += 1

    flags = (p["flags"] | FLAG_TIL04 | FLAG_EXACT_FIT |
             FLAG_SCALES_RESIDENT) & ~FLAG_TIL03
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

    # ---- verify every record against the source --------------------------
    new = parse(blob)
    ndata = blob[new["data_off"]:]
    for e in new["entries"]:
        se = next(x for x in p["entries"] if x["name"] == e["name"])
        if e["kind"] != 0:
            assert ndata[e["f32_off"]:e["f32_off"] + e["f32_bytes"]] == \
                data[se["f32_off"]:se["f32_off"] + se["f32_bytes"]]
            continue
        rows, cols, pad = e["rows"], e["cols"], e["cols_padded"]
        groups = pad // GROUP
        nblocks = (rows + 7) // 8
        short = cols < pad
        coff = 0
        soff = 0
        for g in range(groups):
            tail = short and g == groups - 1
            for b in range(nblocks):
                i = g * nblocks + b
                srec = data[se["code_off"] + i * SRC_REC:
                            se["code_off"] + (i + 1) * SRC_REC]
                su = decode_src(srec)
                if tail:
                    n = TAIL_CODE
                    nrec = ndata[e["code_off"] + coff:
                                 e["code_off"] + coff + n]
                    nu = decode_tail(nrec)
                    ncols = TAIL_COLS
                else:
                    n = CODE
                    nrec = ndata[e["code_off"] + coff:
                                 e["code_off"] + coff + n]
                    nu = decode_full(nrec)
                    ncols = GROUP
                for r in range(ROWS_PER_BLOCK):
                    for c in range(ncols):
                        assert su[r][c] == nu[r][c], \
                            (e["name"], g, b, r, c, su[r][c], nu[r][c])
                    assert ndata[e["scale_off"] + soff + 2 * r:
                                 e["scale_off"] + soff + 2 * r + 2] == \
                        f16_be(struct.unpack_from(">f", srec, SRC_CODE + 4 * r)[0])
                coff += n
                soff += 16
        assert coff == e["code_bytes"], (e["name"], coff, e["code_bytes"])
        assert soff == e["scale_bytes"], (e["name"], soff, e["scale_bytes"])

    print(f"pack      {args.out}")
    print(f"bytes     {len(blob):,}")
    print(f"sha256    {hashlib.sha256(blob).hexdigest()}")
    print(f"tensors   {p['count']} ({sum(1 for s in stats if s['code_bytes'])} quantized)")
    print(f"records   {full_records:,} full + {tail_records:,} tail")
    print(f"code      {sum(s['code_bytes'] for s in stats):,} B")
    print(f"scales    {sum(s['scale_bytes'] for s in stats):,} B")
    print(f"payload   {len(payload):,} B")
    manifest = dict(
        source=dict(path=str(args.src), bytes=len(src),
                    sha256=hashlib.sha256(src).hexdigest()),
        pack=dict(path=str(args.out), bytes=len(blob),
                  sha256=hashlib.sha256(blob).hexdigest(),
                  flags=flags, group=GROUP, bits=5,
                  layout="T64TIL05 40-plane / 24-plane tail, scales resident",
                  record_bytes=REC, tail_record_bytes=TAIL_REC,
                  code_bytes=CODE, tail_code_bytes=TAIL_CODE),
        tensors=stats, full_records=full_records, tail_records=tail_records,
        code_bytes=sum(s["code_bytes"] for s in stats),
        scale_bytes=sum(s["scale_bytes"] for s in stats),
        payload_bytes=len(payload))
    if args.manifest:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
