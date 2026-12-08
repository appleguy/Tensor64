#!/usr/bin/env python3
"""Rewrite a T64TIL04 exact-fit pack so record tensors are code-only.

New layout (header flag bit 6, PB_FLAG_SCALES_RESIDENT):

  record tensor : code planes only, contiguous.  Full records 384 B, exact-fit
                  tails 192 B, so every record start keeps 8/16-byte
                  alignment and a group's byte count is a multiple of 8.
  per tensor    : a separate scale array in record order, 8 big-endian FP16
                  words (16 B) per record, concatenated after the code
                  regions.  The guest preloads the arrays into RDRAM once and
                  the per-token PI stream carries no scale bytes.
  f32 payloads  : unchanged.

The 8 scale words are copied, never requantised, so a decode is exact.

Usage:
  pebble_scale_resident_pack.py --src w6g64_til04_ef.t64p \
      --out w6g64_til04_ef_sr.t64p [--json]
"""
from __future__ import annotations

import argparse
import json
import struct

MAGIC = b"T64PBL01"
NAME_MAX = 40
ENTRY = NAME_MAX + 44
GROUP = 64
RECORD = 400
TAIL_RECORD = 208
CODE = 384
TAIL_CODE = 192
ROWS_PER_BLOCK = 8
FLAG_SCALES_RESIDENT = 64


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
        e["bits"] = struct.unpack_from(">I", blob, o + NAME_MAX + 40)[0]
        entries.append(e)
    return dict(blob=blob, count=count, table_off=table_off, data_off=data_off,
                group=group, flags=flags, entries=entries)


def geometry(e):
    """(records, full_groups, nblocks, has_tail) for a record tensor."""
    groups = e["cols_padded"] // GROUP
    nblocks = (e["rows"] + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
    short = e["cols"] < e["cols_padded"]
    full = groups - 1 if short else groups
    return full * nblocks + (nblocks if short else 0), full, nblocks, short


def is_record(e):
    return e["kind"] == 0 and e["bits"] == 6 and e["cols_padded"] % GROUP == 0


def walk(m, e, code=CODE, rec=RECORD, tail_code=TAIL_CODE, tail_rec=TAIL_RECORD):
    """Yield (code_bytes, scale16) in record order from a pack."""
    data = m["blob"][m["data_off"]:]
    _recs, full, nblocks, short = geometry(e)
    off = e["code_off"]
    for _g in range(full):
        for _b in range(nblocks):
            yield data[off:off + code], data[off + code:off + rec]
            off += rec
    if short:
        for _b in range(nblocks):
            yield data[off:off + tail_code], data[off + tail_code:off + tail_rec]
            off += tail_rec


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
    data = m["blob"][m["data_off"]:]

    plan = []
    n_rec = 0
    n_tail = 0
    for e in m["entries"]:
        rec = {"e": e, "record": is_record(e)}
        if rec["record"]:
            recs, _full, nblocks, short = geometry(e)
            n_rec += recs
            n_tail += nblocks if short else 0
            codes, scales = [], []
            for cb, sc in walk(m, e):
                codes.append(cb)
                scales.append(sc)
            rec["codes"] = b"".join(codes)
            rec["scales"] = b"".join(scales)
            assert len(rec["codes"]) == (recs - (nblocks if short else 0)) * CODE + \
                (nblocks if short else 0) * TAIL_CODE
        plan.append(rec)

    # Payload pass 1: code regions (and copy-through for non-record tensors).
    out = bytearray()
    for rec in plan:
        e = rec["e"]
        rec["code_off_new"] = len(out)
        if rec["record"]:
            out += rec["codes"]
            rec["code_bytes_new"] = len(rec["codes"])
        else:
            out += data[e["code_off"]:e["code_off"] + e["code_bytes"]]
            rec["code_bytes_new"] = e["code_bytes"]

    # Payload pass 2: scale regions.
    for rec in plan:
        e = rec["e"]
        if rec["record"] or e["scale_bytes"]:
            rec["scale_off_new"] = len(out)
        else:
            rec["scale_off_new"] = 0
        if rec["record"]:
            out += rec["scales"]
            rec["scale_bytes_new"] = len(rec["scales"])
        else:
            out += data[e["scale_off"]:e["scale_off"] + e["scale_bytes"]]
            rec["scale_bytes_new"] = e["scale_bytes"]

    # Payload pass 3: f32 regions.
    for rec in plan:
        e = rec["e"]
        if e["f32_bytes"]:
            rec["f32_off_new"] = len(out)
        else:
            rec["f32_off_new"] = 0
        out += data[e["f32_off"]:e["f32_off"] + e["f32_bytes"]]
        rec["f32_bytes_new"] = e["f32_bytes"]

    head = bytearray(m["blob"][:m["data_off"]])
    struct.pack_into(">I", head, 68, m["flags"] | FLAG_SCALES_RESIDENT)
    for rec in plan:
        e = rec["e"]
        struct.pack_into(">10I", head, e["entry_off"] + NAME_MAX,
                         e["rows"], e["cols"], e["cols_padded"], e["kind"],
                         rec["code_off_new"], rec["code_bytes_new"],
                         rec["scale_off_new"], rec["scale_bytes_new"],
                         rec["f32_off_new"], rec["f32_bytes_new"])
    blob = bytes(head) + bytes(out)
    open(args.out, "wb").write(blob)

    # Round trip: decode both packs back to (record, code, scales) and compare.
    m2 = parse(blob)
    scale_bytes = 0
    for a, b in zip(m["entries"], m2["entries"]):
        assert a["name"] == b["name"]
        if not is_record(a):
            assert data[a["code_off"]:a["code_off"] + a["code_bytes"]] == \
                blob[m2["data_off"] + b["code_off"]:m2["data_off"] + b["code_off"] + b["code_bytes"]]
            continue
        scale_bytes += b["scale_bytes"]
        wa = walk(m, a)
        wb = walk(m2, b, code=CODE, rec=CODE, tail_code=TAIL_CODE, tail_rec=TAIL_CODE)
        for ra, rb in zip(wa, wb):
            assert ra[0] == rb[0], f"{a['name']}: code mismatch"
        # Scales live in the separate array: 16 B per record, same order.
        sarr = blob[m2["data_off"] + b["scale_off"]:
                    m2["data_off"] + b["scale_off"] + b["scale_bytes"]]
        src_scales = b"".join(sc for _cb, sc in walk(m, a))
        assert sarr == src_scales, f"{a['name']}: scale mismatch"

    summary = dict(src=args.src, out=args.out, src_bytes=len(src),
                   out_bytes=len(blob), saved_bytes=len(src) - len(blob),
                   records=n_rec, tail_records=n_tail,
                   scale_bytes=scale_bytes, flags=m["flags"] | FLAG_SCALES_RESIDENT,
                   roundtrip="ok")
    print(json.dumps(summary, indent=2) if args.json else
          f"{args.out}: {len(blob)} B, saved {len(src) - len(blob)} B, "
          f"{n_rec} records, scales {scale_bytes} B, roundtrip ok")


if __name__ == "__main__":
    main()
