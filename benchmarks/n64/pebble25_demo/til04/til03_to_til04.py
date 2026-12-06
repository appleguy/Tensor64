#!/usr/bin/env python3
"""TIL03 -> TIL04 converter and verifier (stdlib + struct only).

TIL03 (T64PBL01 container, header flag bit 3 = 8): group-major records of
416 bytes = 384 B six-bit byte planes (lane=row) + 32 B (8 big-endian FP32
row scales). Record stride 416; block b of group g at
code_off + (g*nblocks + b) * 416, scales at +384.

TIL04 (this tool): same container, new header flag bit 4 = 16 marks the
400-byte record layout: 384 B codes (byte-identical to TIL03) + 16 B tail
(8 big-endian FP16 row scales, 2 bytes each). Record stride 400; scales at
+384. code_off/code_bytes describe the 384-B code sub-stream, scale_off/
scale_bytes the 16-B-per-record scale sub-stream, interleaved with a 400-B
stride starting at code_off.

Every TIL03 FP32 scale word must round-trip exactly through FP16
(half -> float32 -> same half, i.e. unpack(pack(x)) == x bit-for-bit); the
converter asserts this per word and refuses to write if any word does not.

Usage:
  til03_to_til04.py convert --src IN.t64p --out OUT.t64p [--manifest M.json]
  til03_to_til04.py verify  --til03 IN.t64p --til04 OUT.t64p

Evidence class: HOST. No network, no console, no SC64.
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
ENTRY = NAME_MAX + 44          # 84
FLAG_TIL03 = 8                 # header flag bit 3: 416-byte records
FLAG_TIL04 = 16                # header flag bit 4: 400-byte records (this tool)
GROUP = 64
ROWS_PER_BLOCK = 8
TIL03_REC = 416
TIL03_CODE = 384
TIL03_SCALE = 32               # 8 * fp32
TIL04_REC = 400
TIL04_CODE = 384               # unchanged
TIL04_SCALE = 16               # 8 * fp16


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
                group=group, flags=flags, entries=entries, blob=blob)


def f32_to_f16(x: float) -> bytes:
    """Round an FP32 to IEEE half (round-to-nearest-even) and return 2 BE bytes."""
    return struct.pack(">e", x)


def f16_to_f32(b: bytes) -> float:
    return struct.unpack(">e", b)[0]


def convert(src: Path, out: Path, manifest: Path | None) -> int:
    blob = src.read_bytes()
    p = parse(blob)
    if p["group"] != GROUP:
        raise SystemExit(f"group {p['group']} != {GROUP}")
    if (p["flags"] & FLAG_TIL03) == 0:
        raise SystemExit("source is not a TIL03 pack (flag bit 3 not set)")
    data = blob[p["data_off"]:]

    table = bytearray()
    payload = bytearray()

    def align():
        while len(payload) % ALIGN:
            payload.append(0)

    stats = []
    words = 0
    for e in p["entries"]:
        if e["kind"] != 0:
            align()
            off = len(payload)
            fblob = data[e["f32_off"]:e["f32_off"] + e["f32_bytes"]]
            if len(fblob) != e["f32_bytes"]:
                raise SystemExit(f"{e['name']}: short f32 payload")
            payload += fblob
            ne = dict(e, f32_off=off, code_off=0, code_bytes=0,
                      scale_off=0, scale_bytes=0)
        else:
            bits = e["bits"]
            if bits != 6:
                raise SystemExit(f"{e['name']}: only 6-bit tensors are supported")
            rows, pad = e["rows"], e["cols_padded"]
            groups = pad // GROUP
            nblocks = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
            nb = groups * nblocks
            need = nb * TIL03_REC
            recs_src = data[e["code_off"]:e["code_off"] + need]
            if len(recs_src) != need:
                raise SystemExit(f"{e['name']}: short TIL03 record stream")
            recs = bytearray()
            for i in range(nb):
                rec = recs_src[i * TIL03_REC:(i + 1) * TIL03_REC]
                codes = rec[:TIL03_CODE]              # unchanged 384 B
                tail = bytearray()
                for r in range(8):
                    x = struct.unpack_from(">f", rec, TIL03_CODE + 4 * r)[0]
                    h = f32_to_f16(x)
                    back = f16_to_f32(h)
                    if struct.pack(">f", back) != struct.pack(">f", x):
                        raise SystemExit(
                            f"scale not FP16-exact {e['name']} rec{i} lane{r}: "
                            f"{x!r} -> {back!r}")
                    tail += h
                    words += 1
                recs += codes + tail
            align()
            off = len(payload)
            payload += recs
            ne = dict(e, code_off=off, code_bytes=nb * TIL04_CODE,
                      scale_off=off + TIL04_CODE, scale_bytes=nb * TIL04_SCALE,
                      f32_off=0, f32_bytes=0)
            stats.append(dict(name=e["name"], bits=bits, rows=rows, cols=e["cols"],
                              groups=groups, blocks=nblocks, records=nb,
                              code_bytes=ne["code_bytes"],
                              scale_bytes=ne["scale_bytes"],
                              records_bytes=nb * TIL04_REC))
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

    flags = (p["flags"] | FLAG_TIL04) & ~FLAG_TIL03
    header = MAGIC + struct.pack(">I", VERSION)
    header += struct.pack(">10I", *p["geom"])
    header += struct.pack(">5I", p["count"], table_off, data_off, p["group"], flags)
    header += struct.pack(">I", 0)
    header += b"\0" * (HEADER - len(header))

    out_blob = header + table
    out_blob += b"\0" * (data_off - len(out_blob))
    out_blob += payload

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(out_blob)

    total_records = sum(s["records"] for s in stats)
    info = dict(
        source=dict(path=str(src), bytes=len(blob),
                    sha256=hashlib.sha256(blob).hexdigest(), flags=p["flags"]),
        output=dict(path=str(out), bytes=len(out_blob),
                    sha256=hashlib.sha256(out_blob).hexdigest(), flags=flags,
                    layout="T64TIL04 group-major 400-byte records (FP16 scale tail)",
                    record_bytes=TIL04_REC),
        tensors=stats, scale_words=words, total_records=total_records,
        bytes_saved_per_token=total_records * (TIL03_REC - TIL04_REC))
    print(json.dumps(info, indent=2))
    if manifest:
        manifest.write_text(json.dumps(info, indent=2) + "\n")
    return 0


def verify(til03: Path, til04: Path) -> int:
    a = parse(til03.read_bytes())
    b = parse(til04.read_bytes())
    if (a["flags"] & FLAG_TIL03) == 0:
        raise SystemExit("til03 source missing flag bit 3")
    if (b["flags"] & FLAG_TIL04) == 0:
        raise SystemExit("til04 source missing flag bit 4")
    da = a["blob"][a["data_off"]:]
    db = b["blob"][b["data_off"]:]
    ea = {e["name"]: e for e in a["entries"]}
    eb = {e["name"]: e for e in b["entries"]}
    if ea.keys() != eb.keys():
        raise SystemExit("tensor name sets differ")
    records = 0
    words = 0
    code_mismatch = 0
    scale_mismatch = 0
    for name in ea:
        ta, tb = ea[name], eb[name]
        if ta["kind"] != 0:
            fa = da[ta["f32_off"]:ta["f32_off"] + ta["f32_bytes"]]
            fb = db[tb["f32_off"]:tb["f32_off"] + tb["f32_bytes"]]
            if fa != fb:
                raise SystemExit(f"f32 payload differs for {name}")
            continue
        na = (ta["rows"] + 7) // 8 * (ta["cols_padded"] // GROUP)
        nb = (tb["rows"] + 7) // 8 * (tb["cols_padded"] // GROUP)
        if na != nb:
            raise SystemExit(f"record count differs for {name}: {na} vs {nb}")
        for i in range(na):
            ra = da[ta["code_off"] + i * TIL03_REC:
                     ta["code_off"] + (i + 1) * TIL03_REC]
            rb = db[tb["code_off"] + i * TIL04_REC:
                     tb["code_off"] + (i + 1) * TIL04_REC]
            if ra[:TIL03_CODE] != rb[:TIL04_CODE]:
                code_mismatch += 1
            for r in range(8):
                x = struct.unpack_from(">f", ra, TIL03_CODE + 4 * r)[0]
                h = rb[TIL04_CODE + 2 * r:TIL04_CODE + 2 * r + 2]
                back = f16_to_f32(h)
                if struct.pack(">f", back) != struct.pack(">f", x):
                    scale_mismatch += 1
                words += 1
            records += 1
    print(json.dumps(dict(
        verified=dict(til03=str(til03), til04=str(til04)),
        records=records, scale_words=words,
        code_mismatch=code_mismatch, scale_mismatch=scale_mismatch,
        ok=(code_mismatch == 0 and scale_mismatch == 0)), indent=2))
    if code_mismatch or scale_mismatch:
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--src", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--manifest", type=Path, default=None)
    v = sub.add_parser("verify")
    v.add_argument("--til03", type=Path, required=True)
    v.add_argument("--til04", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "convert":
        return convert(args.src, args.out, args.manifest)
    return verify(args.til03, args.til04)


if __name__ == "__main__":
    raise SystemExit(main())