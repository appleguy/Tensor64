#!/usr/bin/env python3
"""Append the deterministic cart payload at ROM offset 2 MiB (cart 0x10200000).

Word k (big-endian u32 at payload byte 4k) = (k * 0x9E3779B1) ^ 0xA5A5F00D, the
same formula as payload_word() in main.c. PI DMA reads offset 0..512 KiB; the
cart direct-read row reads 16 KiB at payload offset 1 MiB.

Usage: append_payload.py <rom> [payload_bytes]   (default 2 MiB; the step 9
sustained build uses 18,361,720 B, the adopted 25M pack size).
"""
import struct
import sys
from pathlib import Path

BASE = 0x200000


def payload(words: int) -> bytes:
    return b"".join(struct.pack(">I", ((k * 0x9E3779B1) ^ 0xA5A5F00D) & 0xFFFFFFFF) for k in range(words))


def main() -> None:
    rom = Path(sys.argv[1])
    nbytes = int(sys.argv[2]) if len(sys.argv) > 2 else 0x200000
    if nbytes <= 0 or nbytes % 4:
        raise SystemExit("payload_bytes must be a positive multiple of 4")
    data = rom.read_bytes()
    body = payload(nbytes // 4)
    if len(data) == BASE + len(body) and data[BASE:] == body:
        return
    if len(data) > BASE:
        raise SystemExit("probe ROM overlaps the cart payload at 2 MiB")
    rom.write_bytes(data + bytes(BASE - len(data)) + body)


if __name__ == "__main__":
    main()
