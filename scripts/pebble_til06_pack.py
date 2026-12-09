#!/usr/bin/env python3
"""TIL06 mixed 4/5-bit pack: per-entry record widths, scales resident.

Source: T64PBL01 exact-width pack with per-entry widths (header flags low 3
bits = 0) and big-endian FP16 row scales, e.g. ``mix45safe.gptq.t64p``.

Output records (group-major, block-minor, 8 rows per record):

  5-bit   320 B   the TIL05 40-plane layout, u = code + 16.
  4-bit   256 B   32 planes; byte(plane p, row r) holds two 4-bit
                  digits: low nibble u(col p), high nibble u(col p+32),
                  with u = code + 8.

Every group is a full-width record, including the last group of a tensor
whose columns are not a multiple of 64: its unused columns carry the zero
code (u = 16 for five-bit, u = 8 for four-bit) and the kernel's zero-point
correction cancels them.  There is no short tail record, so the RSP overlay
needs only the full-width entries.

A nibble byte is ``lo | hi << 4``.  Digits are unsigned 0..15 with the model
zero point 8 in the kernel, exactly as the five-bit records use 16.

Scales: 8 big-endian FP16 words per record, copied verbatim from the source
row scales.  Every tensor's scale array is contiguous in one region after all
code streams, in record order, so the guest preloads a single span.  Padding
rows of a partial last block get 0x0000.

Usage:
  pebble_til06_pack.py --src mix45safe.gptq.t64p --out mix45safe.til06.t64p
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "pebble_til05_pack", HERE / "pebble_til05_pack.py")
T5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T5)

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
FLAG_TIL06 = 128

GROUP = 64
ROWS = 8
TAIL_COLS = 32

REC = {4: (256, 128), 5: (320, 192)}   # (full, tail)


def rec_bytes(bits: int, tail: bool) -> int:
    return REC[bits][1 if tail else 0]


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


def decode_exact(data: bytes, e: dict) -> np.ndarray:
    """Signed codes [rows, cols_padded] from the exact-width row-major pack."""
    rows, pad, bits = e["rows"], e["cols_padded"], e["bits"]
    groups = pad // GROUP
    base = e["code_off"]
    if bits == 4:
        row_bytes = pad // 2
        b = np.frombuffer(data, np.uint8, rows * row_bytes, base)
        b = b.reshape(rows, row_bytes)
        lo = (b & 0x0F).astype(np.int64)
        hi = ((b >> 4) & 0x0F).astype(np.int64)
        out = np.empty((rows, pad), np.int64)
        out[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
        out[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
        return out
    if bits == 5:
        row_bytes = groups * 40
        raw = np.frombuffer(data, np.uint8, rows * row_bytes, base)
        b = raw.reshape(rows, groups, 40)
        bits_arr = np.unpackbits(b, axis=2, bitorder="little").reshape(
            rows, groups, GROUP, 5)
        u = (bits_arr.astype(np.int64) << np.arange(5, dtype=np.int64)).sum(axis=-1)
        u = u.reshape(rows, pad)
        return np.where(u >= 16, u - 32, u)
    raise SystemExit(f"{e['name']}: unsupported source width {bits}")


def scales_of(data: bytes, e: dict, blocks: int, groups: int) -> bytes:
    """16 B per record: 8 big-endian FP16 row scales, record order."""
    rows = e["rows"]
    out = bytearray()
    for g in range(groups):
        for b in range(blocks):
            for r in range(ROWS):
                row = b * ROWS + r
                if row < rows:
                    o = e["scale_off"] + (row * groups + g) * 2
                    out += data[o:o + 2]
                else:
                    out += b"\0\0"
    return bytes(out)


def encode_full4(codes: np.ndarray) -> bytes:
    u = codes + 8
    if u.min() < 0 or u.max() > 15:
        raise SystemExit("4-bit code out of range")
    out = bytearray(256)
    for p in range(32):
        for r in range(ROWS):
            out[8 * p + r] = int(u[r, p] | (u[r, p + 32] << 4))
    return bytes(out)


def encode_tail4(codes: np.ndarray) -> bytes:
    u = codes + 8
    out = bytearray(128)
    for p in range(16):
        for r in range(ROWS):
            out[8 * p + r] = int(u[r, p] | (u[r, p + 16] << 4))
    return bytes(out)


def decode_full4(rec: bytes) -> np.ndarray:
    u = np.zeros((ROWS, GROUP), np.int64)
    for p in range(32):
        for r in range(ROWS):
            v = rec[8 * p + r]
            u[r, p] = v & 0x0F
            u[r, p + 32] = v >> 4
    return u


def decode_tail4(rec: bytes) -> np.ndarray:
    u = np.zeros((ROWS, GROUP), np.int64)
    for p in range(16):
        for r in range(ROWS):
            v = rec[8 * p + r]
            u[r, p] = v & 0x0F
            u[r, p + 16] = v >> 4
    return u


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    src = args.src.read_bytes()
    p = parse(src)
    if p["group"] != GROUP:
        raise SystemExit(f"group {p['group']} != {GROUP}")
    if p["flags"] & (FLAG_TIL03 | FLAG_TIL04 | FLAG_TIL06):
        raise SystemExit("source is already a record-layout pack")
    data = src[p["data_off"]:]

    table = bytearray()
    payload = bytearray()
    pending = []
    stats = []
    src_code = 0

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
            pending.append((dict(e, f32_off=off, code_off=0, code_bytes=0,
                                 scale_off=0, scale_bytes=0), None, b"", b""))
            continue
        bits = e["bits"]
        if bits not in REC:
            raise SystemExit(f"{e['name']}: width {bits} not supported")
        rows, cols, pad = e["rows"], e["cols"], e["cols_padded"]
        groups = pad // GROUP
        blocks = (rows + ROWS - 1) // ROWS
        short = cols < pad
        tail_cols = cols - (groups - 1) * GROUP if short else GROUP
        if short and not (1 <= tail_cols <= TAIL_COLS):
            raise SystemExit(f"{e['name']}: tail cols {tail_cols} > {TAIL_COLS}")
        codes = decode_exact(data, e)
        src_code += e["code_bytes"]

        recs = []
        for g in range(groups):
            for b in range(blocks):
                c = codes[b * ROWS:(b + 1) * ROWS,
                          g * GROUP:(g + 1) * GROUP]
                if c.shape[0] < ROWS:
                    c = np.vstack([c, np.zeros((ROWS - c.shape[0], GROUP),
                                               np.int64)])
                if bits == 5:
                    rec = T5.encode_full(c + 16)
                else:
                    rec = encode_full4(c)
                recs.append(rec)
        codes_blob = b"".join(recs)
        scales_blob = scales_of(data, e, blocks, groups)

        align()
        off = len(payload)
        payload += codes_blob
        if len(payload) % ALIGN:
            raise SystemExit(f"{e['name']}: code stream breaks alignment")
        ne = dict(e, code_off=off, code_bytes=len(codes_blob),
                  scale_off=0, scale_bytes=len(scales_blob),
                  f32_off=0, f32_bytes=0)
        pending.append((ne, codes, codes_blob, scales_blob))
        stats.append(dict(name=e["name"], bits=bits, rows=rows, cols=cols,
                          groups=groups, blocks=blocks,
                          tail_cols=tail_cols if short else 0,
                          src_code=e["code_bytes"],
                          code_bytes=len(codes_blob),
                          scale_bytes=len(scales_blob)))

    for ne, _c, _cb, sc in pending:
        if not sc:
            continue
        align()
        ne["scale_off"] = len(payload)
        payload += sc

    for ne, _c, _cb, _sc in pending:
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

    flags = (p["flags"] | FLAG_TIL06 | FLAG_EXACT_FIT |
             FLAG_SCALES_RESIDENT) & ~(FLAG_TIL03 | FLAG_TIL04)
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

    # ---- verify every record against the source -------------------------
    new = parse(blob)
    ndata = blob[new["data_off"]:]
    bad = 0
    for e in new["entries"]:
        se = next(x for x in p["entries"] if x["name"] == e["name"])
        if e["kind"] != 0:
            assert ndata[e["f32_off"]:e["f32_off"] + e["f32_bytes"]] == \
                data[se["f32_off"]:se["f32_off"] + se["f32_bytes"]], e["name"]
            continue
        rows, cols, pad, bits = e["rows"], e["cols"], e["cols_padded"], e["bits"]
        groups = pad // GROUP
        blocks = (rows + ROWS - 1) // ROWS
        short = cols < pad
        ref = decode_exact(data, se)
        src_scales = scales_of(data, se, blocks, groups)
        for g in range(groups):
            take = min(cols - g * GROUP, GROUP)
            for b in range(blocks):
                o = (e["code_off"] + g * blocks * rec_bytes(bits, False) +
                     b * rec_bytes(bits, False))
                rec = blob[new["data_off"] + o:
                           new["data_off"] + o + rec_bytes(bits, False)]
                if bits == 5:
                    u = T5.decode_full(rec)
                    got = np.asarray(u, dtype=np.int64) - 16
                else:
                    u = decode_full4(rec)
                    got = u.astype(np.int64) - 8
                exp = ref[b * ROWS:(b + 1) * ROWS,
                          g * GROUP:(g + 1) * GROUP]
                if exp.shape[0] < ROWS:
                    exp = np.vstack([exp, np.zeros((ROWS - exp.shape[0],
                                                    GROUP), np.int64)])
                if not np.array_equal(got[:, :take], exp[:, :take]):
                    bad += 1
                    if bad <= 3:
                        d = np.nonzero(got[:, :take] != exp[:, :take])
                        print(f"record mismatch {e['name']} g{g} b{b} "
                              f"at {d[0][0]},{d[1][0]}: {got[d][0]} != {exp[d][0]}")
                so = e["scale_off"] + (g * blocks + b) * 16
                if blob[new["data_off"] + so:new["data_off"] + so + 16] != \
                        src_scales[(g * blocks + b) * 16:
                                                           (g * blocks + b + 1) * 16]:
                    raise SystemExit(f"scale mismatch {e['name']} g{g} b{b}")
    if bad:
        raise SystemExit(f"{bad} record round-trip mismatches")

    out_sha = hashlib.sha256(blob).hexdigest()
    new_code = sum(s["code_bytes"] for s in stats)
    summary = dict(schema="t64.pebble25.til06_pack.v1", src=str(args.src),
                   src_sha256=hashlib.sha256(src).hexdigest(),
                   out=str(args.out), out_sha256=out_sha,
                   flags=flags, src_code_bytes=src_code,
                   code_bytes=new_code,
                   saved_bytes=src_code - new_code,
                   tensors=stats)
    man = args.out.with_suffix(".manifest.json")
    man.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {args.out} sha {out_sha[:16]} "
          f"code {new_code} B (saved {src_code - new_code} B, "
          f"{100.0 * (src_code - new_code) / src_code:.2f}%)")
    print(f"verified {len(stats)} tensor records round-trip; manifest {man}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
