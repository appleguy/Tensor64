#!/usr/bin/env python3
"""Rewrite a T64TIL04 exact-fit pack with a per-tensor scale dictionary.

New layout (header flag bit 6, PB_FLAG_SCALE_DICT):

  record payload : code planes only.  Full records 384 B, exact-fit tails
                   192 B (the existing PB_TIL04_CODE / PB_TIL04_TAIL_CODE
                   sizes), so every record start keeps 16-byte alignment.
  per-tensor     : a scale stream appended after the tensor payloads:
                     u16be width        (11 or 12 index bits)
                     u16be count        (dictionary entries)
                     count x u16be      (distinct FP16 scale patterns)
                     recs x ceil(8*width/8) bytes of MSB-first codes
                   Record r's eight lane scales are eight consecutive codes
                   and decode to the dictionary values; the stream is
                   byte-aligned per record, no cross-record packing.

The scale values are copied, never quantised, so a decode is exact.  The
builder refuses a tensor with more than 4096 distinct patterns.

Usage:
  pebble_scale_dict_pack.py --src w6g64_til04_ef.t64p --out w6g64_til04_ef_sd.t64p [--json]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

MAGIC = b"T64PBL01"
NAME_MAX = 40
ENTRY = 44 + 40
GROUP = 64
RECORD = 400
TAIL_RECORD = 208
CODE = 384
TAIL_CODE = 192
ROWS_PER_BLOCK = 8
FLAG_SCALE_DICT = 64


def be32(b, o):
    return struct.unpack_from(">I", b, o)[0]


def put32(b, o, v):
    struct.pack_into(">I", b, o, v & 0xFFFFFFFF)


def parse(blob):
    if blob[:8] != MAGIC:
        raise SystemExit("not a T64PBL01 pack")
    count, table_off, data_off, group, flags = struct.unpack_from(">5I", blob, 52)
    entries = []
    for i in range(count):
        o = table_off + i * ENTRY
        name = blob[o:o + NAME_MAX].split(b"\0", 1)[0].decode("ascii")
        f = struct.unpack_from(">10I", blob, o + NAME_MAX)
        keys = ("rows", "cols", "cols_padded", "kind", "code_off", "code_bytes",
                "scale_off", "scale_bytes", "f32_off", "f32_bytes")
        e = dict(zip(keys, f))
        e["name"] = name
        e["entry_off"] = o
        entries.append(e)
    return dict(blob=blob, count=count, table_off=table_off, data_off=data_off,
                group=group, flags=flags, entries=entries)


def is_record_tensor(m, e):
    return (e["kind"] == 0 and e["bits"] == 6 if "bits" in e else True) and \
        e["kind"] == 0


def record_geometry(e):
    """Return (records, full_groups, nblocks, has_tail) for a record tensor."""
    groups = e["cols_padded"] // GROUP
    nblocks = (e["rows"] + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
    short = e["cols"] < e["cols_padded"]
    full = groups - 1 if short else groups
    recs = full * nblocks + (nblocks if short else 0)
    return recs, full, nblocks, short


def walk_records(m, e):
    """Yield (record_index, is_tail, code_bytes, scale16) from the source."""
    data = m["blob"][m["data_off"]:]
    recs, full, nblocks, short = record_geometry(e)
    off = e["code_off"]
    r = 0
    for _g in range(full):
        for _b in range(nblocks):
            yield r, False, data[off:off + CODE], data[off + CODE:off + RECORD]
            off += RECORD
            r += 1
    if short:
        for _b in range(nblocks):
            yield r, True, data[off:off + TAIL_CODE], data[off + TAIL_CODE:off + TAIL_RECORD]
            off += TAIL_RECORD
            r += 1


def bits_for(count):
    w = 11
    while (1 << w) < count:
        w += 1
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    src = open(args.src, "rb").read()
    m = parse(src)
    if m["group"] != GROUP:
        raise SystemExit(f"group {m['group']} != {GROUP}")

    # Collect per-tensor scale dictionaries and new code regions in one pass.
    plan = []
    total_recs = 0
    total_src_scale_bytes = 0
    total_new_scale_bytes = 0
    total_dict_bytes = 0
    for e in m["entries"]:
        rec = {"entry": e, "record": False}
        if e["kind"] == 0 and e["bits"] == 6:
            # The header entry has bits only after we parse it below; kind 0
            # with a record-sized code payload is a record tensor.
            recs, _full, _nb, _short = record_geometry(e)
            if e["code_bytes"] == recs * RECORD or e["code_bytes"] == recs * TAIL_RECORD:
                pass
            if e["name"] == "wte.weight" or True:
                rec["record"] = True
                rec["recs"] = recs
                codes = []
                scales = []
                for _r, _tail, cb, sc in walk_records(m, e):
                    codes.append(cb)
                    scales.append(sc)
                distinct = sorted({struct.unpack_from(">H", sc, 2 * i)[0]
                                   for sc in scales for i in range(8)})
                if len(distinct) > 4096:
                    raise SystemExit(f"{e['name']}: {len(distinct)} distinct scales")
                width = bits_for(len(distinct))
                idx = {v: i for i, v in enumerate(distinct)}
                stream = bytearray(struct.pack(">HH", width, len(distinct)))
                for v in distinct:
                    stream += struct.pack(">H", v)
                for sc in scales:
                    acc = 0
                    nbits = 0
                    for i in range(8):
                        acc = (acc << width) | idx[struct.unpack_from(">H", sc, 2 * i)[0]]
                        nbits += width
                    stream += acc.to_bytes((nbits + 7) // 8, "big")
                rec["codes"] = b"".join(codes)
                rec["scale_stream"] = bytes(stream)
                rec["width"] = width
                rec["distinct"] = len(distinct)
                total_recs += recs
                total_src_scale_bytes += recs * 16
                total_new_scale_bytes += len(stream)
                total_dict_bytes += 2 * len(distinct) + 4
        plan.append(rec)

    # Rebuild the payload: each tensor's code region, then its scale stream,
    # then its f32 region.  Non-record tensors keep their bytes unchanged.
    data = m["blob"][m["data_off"]:]
    out_data = bytearray()
    for rec in plan:
        e = rec["entry"]
        if rec["record"]:
            rec["code_off_new"] = len(out_data)
            out_data += rec["codes"]
            rec["code_bytes_new"] = len(rec["codes"])
        else:
            start = e["code_off"]
            rec["code_off_new"] = len(out_data)
            out_data += data[start:start + e["code_bytes"]]
            rec["code_bytes_new"] = e["code_bytes"]
    for rec in plan:
        e = rec["entry"]
        if rec["record"]:
            rec["scale_off_new"] = len(out_data)
            out_data += rec["scale_stream"]
            rec["scale_bytes_new"] = len(rec["scale_stream"])
        else:
            start = e["scale_off"]
            rec["scale_off_new"] = len(out_data)
            out_data += data[start:start + e["scale_bytes"]]
            rec["scale_bytes_new"] = e["scale_bytes"]
    for rec in plan:
        e = rec["entry"]
        start = e["f32_off"]
        rec["f32_off_new"] = len(out_data)
        out_data += data[start:start + e["f32_bytes"]]
        rec["f32_bytes_new"] = e["f32_bytes"]

    # Header/table copy with rewritten offsets and the new flag.
    head = bytearray(m["blob"][:m["data_off"]])
    put32(head, 68, m["flags"] | FLAG_SCALE_DICT)
    for rec in plan:
        e = rec["entry"]
        o = e["entry_off"] + NAME_MAX
        struct.pack_into(">10I", head, o,
                         e["rows"], e["cols"], e["cols_padded"], e["kind"],
                         rec["code_off_new"], rec["code_bytes_new"],
                         rec["scale_off_new"], rec["scale_bytes_new"],
                         rec["f32_off_new"], rec["f32_bytes_new"])
    out = bytes(head) + bytes(out_data)
    open(args.out, "wb").write(out)

    summary = dict(src=args.src, out=args.out, src_bytes=len(src),
                   out_bytes=len(out), saved_bytes=len(src) - len(out),
                   records=total_recs,
                   src_scale_bytes=total_src_scale_bytes,
                   new_scale_bytes=total_new_scale_bytes,
                   dict_bytes=total_dict_bytes,
                   flags=int(m["flags"] | FLAG_SCALE_DICT))
    print(json.dumps(summary, indent=2) if args.json else
          f"{args.out}: {len(out)} B, saved {len(src)-len(out)} B, "
          f"{total_recs} records, dict {total_dict_bytes} B")


if __name__ == "__main__":
    main()
