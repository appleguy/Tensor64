#!/usr/bin/env python3
"""Append the deterministic 2 MiB cart payload at ROM offset 2 MiB (cart 0x10200000).

Word k (big-endian u32 at payload byte 4k) = (k * 0x9E3779B1) ^ 0xA5A5F00D, the
same formula as payload_word() in main.c. PI DMA reads offset 0..512 KiB; the
cart direct-read row reads 16 KiB at payload offset 1 MiB.
"""
import struct
import sys
from pathlib import Path

BASE = 0x200000
WORDS = 0x200000 // 4


def payload() -> bytes:
    return b"".join(struct.pack(">I", ((k * 0x9E3779B1) ^ 0xA5A5F00D) & 0xFFFFFFFF) for k in range(WORDS))


def main() -> None:
    rom = Path(sys.argv[1])
    data = rom.read_bytes()
    body = payload()
    if len(data) == BASE + len(body) and data[BASE:] == body:
        return
    if len(data) > BASE:
        raise SystemExit("probe ROM overlaps the cart payload at 2 MiB")
    rom.write_bytes(data + bytes(BASE - len(data)) + body)


if __name__ == "__main__":
    main()
