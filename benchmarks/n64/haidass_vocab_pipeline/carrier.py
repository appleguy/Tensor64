"""Compose only the new synthetic ROM bytes. Preserve the first HVW packets."""
import struct
import sys

BAND = 66048
CODES = 65536


def mix(x):
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def payload():
    yield bytes(37472 - 4096)
    for band in range(10):
        yield bytes(mix(band * BAND + code + 0x2437) >> 24 for code in range(CODES))
        yield b"".join(struct.pack(">I", 0x3B000000 | (mix(1 + band * 128 + row) & 0x7FFFFF))
                       for row in range(128))


if __name__ == "__main__":
    sys.stdout.buffer.writelines(payload())
