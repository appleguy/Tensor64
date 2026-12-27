"""Build two synthetic Q8_0 bands in the native RSP layout for the PI probe."""

import argparse
from pathlib import Path
import struct

from export_q8_band import BLOCK, BLOCKS, ROWS, interleave, positive_normal


PAGE = 0x20000
OFFSET = 0x80000
BAND_BYTES = 104448
DENSE_BANDS = 8
PERIOD_BANDS = 64
FULL_HEAD_BANDS = 250


def packed_band(band):
    state = (0x50524131, 0x9293C811)[band]
    scales = (0x1735, 0x1A71, 0x2457, 0x2945, 0x2B35)
    disk = bytearray()
    for row in range(ROWS):
        for block in range(BLOCKS):
            disk.extend(struct.pack("<H", scales[(row * 3 + block + band) % len(scales)]))
            for _ in range(BLOCK):
                state ^= (state << 13) & 0xFFFFFFFF
                state ^= state >> 17
                state ^= (state << 5) & 0xFFFFFFFF
                disk.append(((state >> 24) - 128) & 255)
    codes, half = interleave(disk)
    assert all(map(positive_normal, half))
    payload = codes + struct.pack(f">{len(half)}H", *half)
    assert len(payload) == BAND_BYTES
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("--verify-rom", type=Path)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--dense", action="store_true")
    placement.add_argument("--period", action="store_true")
    placement.add_argument("--full-head", action="store_true")
    args = parser.parse_args()
    bands = (FULL_HEAD_BANDS if args.full_head else PERIOD_BANDS if args.period
             else DENSE_BANDS if args.dense else 0)
    if args.verify_rom:
        expected = args.payload.read_bytes()
        rom = args.verify_rom.read_bytes()
        assert rom[OFFSET : OFFSET + len(expected)] == expected
        assert b"T64STATUS1" in rom and b"T64WORK1" in rom
        if args.full_head:
            assert len(expected) == FULL_HEAD_BANDS * BAND_BYTES
            payload_end = OFFSET + len(expected)
            assert payload_end == 0x1967000 and len(rom) == 0x1968000
            assert not any(rom[payload_end:])
        elif args.period:
            assert len(expected) == PERIOD_BANDS * BAND_BYTES and len(rom) == 0x6E0000
        elif args.dense:
            assert len(expected) == DENSE_BANDS * BAND_BYTES and len(rom) < 0x160000
        else:
            assert len(rom) < 0x100000
        stride = BAND_BYTES if bands else PAGE
        print(f"{args.verify_rom}: A=0x{OFFSET:x} B=0x{OFFSET + stride:x} "
              f"bytes={BAND_BYTES} stride={stride} ROM={len(rom)}")
    else:
        a, b = packed_band(0), packed_band(1)
        assert a != b
        args.payload.write_bytes((a + b) * (bands // 2) if bands
                                 else a.ljust(PAGE, b"\0") + b)


if __name__ == "__main__":
    main()
