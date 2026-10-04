#!/usr/bin/env python3
"""Validate a 32 KiB T64HW02 SRAM image and extract its CSV-like payload."""

import argparse
import pathlib
import struct
import sys
import zlib


HEADER_SIZE = 32
IMAGE_SIZE = 32768
MAGIC = b"T64HW02\0"
DONE = 0x444F4E45


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sram_image", type=pathlib.Path)
    parser.add_argument("-o", "--output", type=pathlib.Path,
                        help="write extracted telemetry text here (default: stdout)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="also accept a valid RUN! checkpoint without a DONE marker")
    args = parser.parse_args()

    image = args.sram_image.read_bytes()
    if len(image) < HEADER_SIZE:
        parser.error("SRAM image is shorter than the 32-byte T64HW02 header")
    if image[:8] != MAGIC:
        parser.error("missing T64HW02 magic; use the raw SRAM dump without byte swapping")
    length, expected_crc, marker, sequence, ticks_per_sec, reserved = struct.unpack(
        ">6I", image[8:32])
    if marker != DONE and not (args.allow_partial and marker == 0x52554E21):
        parser.error(f"capture is incomplete (state marker 0x{marker:08x}, sequence {sequence})")
    if length > len(image) - HEADER_SIZE:
        parser.error(f"payload length {length} exceeds available SRAM bytes")
    payload = image[HEADER_SIZE:HEADER_SIZE + length]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        parser.error(f"payload CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}")
    if ticks_per_sec == 0:
        parser.error("invalid zero tick rate")

    if args.output:
        args.output.write_bytes(payload)
    else:
        sys.stdout.buffer.write(payload)
    state = "complete" if marker == DONE else "partial checkpoint"
    print(f"validated T64HW02 {state}: bytes={length} crc32={actual_crc:08x} "
          f"sequence={sequence} ticks_per_sec={ticks_per_sec} reserved={reserved}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
