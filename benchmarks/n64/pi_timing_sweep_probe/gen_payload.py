#!/usr/bin/env python3
"""Generate the 4 MiB payload for the PI DOM1 timing sweep probe.

Payload layout:
  64 chunks x 64 KiB = 4 MiB (4,194,304 bytes).
  Chunk c (0..63) is 16,384 xorshift32 words (big-endian), seeded with
  0x9E3779B9 * (c + 1).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

PAYLOAD_SEED_BASE = 0x9E3779B9
CHUNKS = 64
CHUNK_BYTES = 65536
CHUNK_WORDS = CHUNK_BYTES // 4


def xorshift32(state: int) -> int:
    state &= 0xFFFFFFFF
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def chunk_initial_seed(c: int) -> int:
    return (PAYLOAD_SEED_BASE * (c + 1)) & 0xFFFFFFFF


def generate_chunk_words(c: int) -> list[int]:
    state = chunk_initial_seed(c)
    words = [0] * CHUNK_WORDS
    for i in range(CHUNK_WORDS):
        state = xorshift32(state)
        words[i] = state
    return words


def generate_chunk_bytes(c: int) -> bytes:
    words = generate_chunk_words(c)
    return struct.pack(f">{len(words)}I", *words)


def generate_payload() -> bytes:
    chunks = [generate_chunk_bytes(c) for c in range(CHUNKS)]
    return b"".join(chunks)


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("payload.bin")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = generate_payload()
    assert len(payload) == CHUNKS * CHUNK_BYTES, f"invalid payload length {len(payload)}"
    out_path.write_bytes(payload)
    print(f"Wrote {len(payload)} bytes to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
