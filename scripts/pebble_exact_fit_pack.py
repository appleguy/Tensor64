#!/usr/bin/env python3
"""Shrink the padded tail group of a T64TIL04 pack to 208-byte records.

The T64TIL04 layout stores every 8-row x 64-column block as a 400-byte record
(384 B of six-bit planes + 16 B of FP16 row scales).  A 608-column tensor is
padded to 640, so its last (tenth) 64-column group has only 32 real columns
and 32 zero-point columns.  The T64TIL04 record still spends 48 planes on it.

This script rewrites only those tail groups:

    tail record = 24 byte planes (192 B) + 16 B scales = 208 B

Columns 0..23 stay in the low six bits of planes 0..23.  Columns 24..31 are
the three 2-bit fields of the same 24 planes (field i of column 24+m rides in
the high two bits of plane 8*i+m), exactly the packing the full 64-column
record uses for columns 48..63 in planes m/16+m/32+m.  The RSP tail kernel
multiplies those fields by 4, 16 and 64 times x[24..31].

Header flag bit 5 (value 32, PB_FLAG_EXACT_FIT) marks the layout.  Every
other byte of the pack is copied unchanged; code_off/scale_off/f32_off are
rewritten because the payload shrinks.

Usage:
    pebble_exact_fit_pack.py --src w6g64_til04.t64p --out w6g64_til04_ef.t64p

Evidence class: HOST (byte-level decode of every rewritten tail record
against the source record it came from).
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
ENTRY = NAME_MAX + 44          # name + 10 u32 + bits
FLAG_TIL03 = 8
FLAG_TIL04 = 16
FLAG_EXACT_FIT = 32
GROUP = 64
ROWS_PER_BLOCK = 8
RECORD = 400                   # TIL04: 384 code + 16 fp16 scales
TAIL_RECORD = 208              # 192 code (24 planes) + 16 fp16 scales
TAIL_CODE = 192
TAIL_COLS = 32                 # columns kept by the 24-plane tail
BIAS = 32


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


def decode_planes(rec: bytes, planes: int) -> list[list[int]]:
    """Decode one record's first `planes` byte planes to u[row][col]."""
    cols = 48 + 16                     # 64 columns of the full layout
    u = [[0] * cols for _ in range(8)]
    for q in range(planes):
        for r in range(8):
            v = rec[8 * q + r]
            u[r][q] |= v & 0x3F
            u[r][48 + (q & 15)] |= ((v >> 6) & 3) << (2 * (q >> 4))
    return u


def encode_tail(rec: bytes) -> bytes:
    """Repack one 400-byte TIL04 record's 32 real columns into 24 planes."""
    u = decode_planes(rec, 32)
    out = bytearray(TAIL_RECORD)
    for q in range(24):
        shift = 2 * (q >> 3)           # field 0/1/2 of column 24 + (q & 7)
        for r in range(8):
            v = u[r][q] & 0x3F
            v |= ((u[r][24 + (q & 7)] >> shift) & 3) << 6
            out[8 * q + r] = v
    out[TAIL_CODE:] = rec[384:400]
    return bytes(out)


def decode_tail(rec: bytes) -> list[list[int]]:
    u = [[0] * 64 for _ in range(8)]
    for q in range(24):
        shift = 2 * (q >> 3)
        for r in range(8):
            v = rec[8 * q + r]
            u[r][q] = v & 0x3F
            u[r][24 + (q & 7)] |= ((v >> 6) & 3) << shift
    return u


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
    if not (p["flags"] & FLAG_TIL04):
        raise SystemExit("source pack is not T64TIL04 (flag bit 4 clear)")
    if p["flags"] & FLAG_EXACT_FIT:
        raise SystemExit("source pack is already exact-fit")
    data = src[p["data_off"]:]

    table = bytearray()
    payload = bytearray()
    stats = []
    tail_records = 0
    tail_bytes = 0

    def align():
        while len(payload) % ALIGN:
            payload.append(0)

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
            if e["bits"] != 6:
                raise SystemExit(f"{e['name']}: only 6-bit tensors are supported")
            rows, cols, pad = e["rows"], e["cols"], e["cols_padded"]
            groups = pad // GROUP
            nblocks = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
            short = cols < pad
            tail_cols = cols - (groups - 1) * GROUP if short else GROUP
            if short and not (1 <= tail_cols <= TAIL_COLS):
                raise SystemExit(f"{e['name']}: tail cols {tail_cols} > {TAIL_COLS}")
            recs = bytearray()
            for g in range(groups):
                for b in range(nblocks):
                    i = g * nblocks + b
                    rec = data[e["code_off"] + i * RECORD:
                               e["code_off"] + (i + 1) * RECORD]
                    if len(rec) != RECORD:
                        raise SystemExit(f"{e['name']}: short record {i}")
                    if short and g == groups - 1:
                        recs += encode_tail(rec)
                        tail_records += 1
                        tail_bytes += TAIL_RECORD
                    else:
                        recs += rec
            align()
            off = len(payload)
            payload += recs
            code_bytes = (groups - 1) * nblocks * 384 if short else \
                groups * nblocks * 384
            if short:
                code_bytes += nblocks * TAIL_CODE
            ne = dict(e, code_off=off, code_bytes=code_bytes,
                      scale_off=off + (384 if not short else TAIL_CODE),
                      scale_bytes=((groups - 1) * nblocks * 16 +
                                   nblocks * 16))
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
                          payload=ne["code_bytes"] + ne["scale_bytes"] + ne["f32_bytes"]))

    table_off = HEADER
    data_off = table_off + len(table)
    while data_off % ALIGN:
        data_off += 1

    flags = (p["flags"] | FLAG_EXACT_FIT) & ~FLAG_TIL03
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

    # ---- verify every record against the source pack ----------------------
    new = parse(blob)
    ndata = blob[new["data_off"]:]
    checked_full = checked_tail = 0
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
        for g in range(groups):
            tail = short and g == groups - 1
            for b in range(nblocks):
                i = g * nblocks + b
                srec = data[se["code_off"] + i * RECORD:
                            se["code_off"] + (i + 1) * RECORD]
                if tail:
                    nrec = ndata[e["code_off"] + g * nblocks * RECORD +
                                 b * TAIL_RECORD:
                                 e["code_off"] + g * nblocks * RECORD +
                                 (b + 1) * TAIL_RECORD]
                    assert len(nrec) == TAIL_RECORD
                    su = decode_planes(srec, 32)
                    nu = decode_tail(nrec)
                    for r in range(8):
                        for c in range(TAIL_COLS):
                            assert su[r][c] == nu[r][c], \
                                (e["name"], g, b, r, c, su[r][c], nu[r][c])
                    assert nrec[TAIL_CODE:] == srec[384:400]
                    checked_tail += 1
                else:
                    nrec = ndata[e["code_off"] + i * RECORD:
                                 e["code_off"] + (i + 1) * RECORD]
                    assert nrec == srec, (e["name"], g, b)
                    checked_full += 1

    src_quant = sum(x["code_bytes"] + x["scale_bytes"]
                    for x in p["entries"] if x["kind"] == 0)
    new_quant = sum(x["code_bytes"] + x["scale_bytes"]
                    for x in new["entries"] if x["kind"] == 0)
    manifest = dict(
        source=dict(path=str(args.src), bytes=len(src),
                    sha256=hashlib.sha256(src).hexdigest()),
        pack=dict(path=str(args.out), bytes=len(blob),
                  sha256=hashlib.sha256(blob).hexdigest(),
                  flags=flags, group=GROUP,
                  layout="T64TIL04 + exact-fit 208-byte tail records",
                  record_bytes=RECORD, tail_record_bytes=TAIL_RECORD),
        tail_records=tail_records, tail_bytes=tail_bytes,
        quant_bytes_before=src_quant, quant_bytes_after=new_quant,
        bytes_saved=src_quant - new_quant,
        checked_full_records=checked_full,
        checked_tail_records=checked_tail,
        tensors=stats)
    print(json.dumps(manifest, indent=2))
    if args.manifest:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
