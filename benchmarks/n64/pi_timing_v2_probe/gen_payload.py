#!/usr/bin/env python3
"""Generate the 24 MiB payload for the PI DOM1 soak probe (same chunk scheme as pi_timing_sweep_probe).

384 chunks x 64 KiB; chunk c is 16,384 big-endian xorshift32 words seeded with 0x9E3779B9 * (c + 1).
Host helper for a physical-probe build (the PRNG stream must match main.c), not fleet/ops code.
"""
import struct
import sys
from pathlib import Path

SEED = 0x9E3779B9
CHUNKS = 384
CHUNK_WORDS = 16384


def chunk(c: int) -> bytes:
    s = (SEED * (c + 1)) & 0xFFFFFFFF
    out = []
    for _ in range(CHUNK_WORDS):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        out.append(s)
    return struct.pack(f">{CHUNK_WORDS}I", *out)


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("payload.bin")
    p.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(chunk(c) for c in range(CHUNKS))
    p.write_bytes(data)
    print(f"Wrote {len(data)} bytes to {p}")
