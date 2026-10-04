#!/usr/bin/env python3
"""Mark a generated big-endian N64 ROM with the NZL SRAM-compatible ID."""

import pathlib
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} ROM.z64", file=sys.stderr)
        return 2
    path = pathlib.Path(sys.argv[1])
    data = bytearray(path.read_bytes())
    if len(data) < 0x40 or data[:4] != b"\x80\x37\x12\x40":
        print(f"not a big-endian N64 .z64 ROM: {path}", file=sys.stderr)
        return 1
    data[0x3B:0x3E] = b"NZL"
    path.write_bytes(data)
    print(f"patched {path}: header[0x3b:0x3e]=NZL (32 KiB SRAM)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
