#!/usr/bin/env python3
"""Decode the 64-byte Tensor64 RI/RDRAM probe SRAM journal record."""

from __future__ import annotations

import argparse
import binascii
import pathlib
import struct
import sys

MAGIC = 0x5436524A
VERSION = 1
NAMES = {
    0: "none",
    1: "boot",
    2: "baseline_begin",
    3: "baseline_pass",
    4: "baseline_fail",
    5: "armed",
    6: "candidate_begin",
    7: "candidate_pass",
    8: "candidate_fail",
    9: "restore_fail",
    10: "done",
}


def crc32(data: bytes) -> int:
    return binascii.crc32(data) & 0xFFFFFFFF


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sram", type=pathlib.Path)
    ap.add_argument("--offset", type=lambda x: int(x, 0), default=0)
    args = ap.parse_args()

    data = args.sram.read_bytes()
    rec = data[args.offset:args.offset + 64]
    if len(rec) < 64:
        print(f"short journal record: {len(rec)} bytes", file=sys.stderr)
        return 2

    vals = struct.unpack(">12I16s", rec)
    (magic, version, seq, stage, baseline, candidate, index, count,
     detail0, detail1, ticks, stored_crc, _reserved) = vals
    calc_crc = crc32(rec[:44])

    print(f"magic=0x{magic:08x} ({'ok' if magic == MAGIC else 'BAD'})")
    print(f"version={version} ({'ok' if version == VERSION else 'unexpected'})")
    print(f"sequence={seq}")
    print(f"stage={stage} ({NAMES.get(stage, 'unknown')})")
    print(f"baseline_latency_reg=0x{baseline:08x}")
    print(f"candidate_latency_reg=0x{candidate:08x}")
    print(f"candidate_index={index}")
    print(f"candidate_count={count}")
    print(f"detail0=0x{detail0:08x} ({detail0})")
    print(f"detail1=0x{detail1:08x} ({detail1})")
    print(f"ticks={ticks}")
    print(f"crc32=0x{stored_crc:08x} calculated=0x{calc_crc:08x} "
          f"({'ok' if stored_crc == calc_crc else 'BAD'})")

    if magic != MAGIC or version != VERSION or stored_crc != calc_crc:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
