#!/usr/bin/env python3
"""Payload and independent check references for the weight-check probe.

Host helper for a physical-probe build (the PRNG stream and the check layout must match wc_checks.h / main.c),
not fleet/ops code. The references here are written independently of the C: zlib.crc32, numpy uint64 cumulative
sums for Fletcher-64, numpy big-endian 16-bit lane sums for the RSP-style signature.

payload.bin: 6 packs x 1,378,688 B; pack p word w = xorshift32 stream seeded WC_SEED * (p + 1), big-endian.
checks.bin : 6 x 64 B entries: crc32 u32, pad u32, fl_s1 u64, fl_s2 u64, sig[8] u16 (all big-endian), zero pad.
Design and predictions: docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

SEED = 0x9E3779B9
PACKS = 6
PACK_BYTES = 1378688
PACK_WORDS = PACK_BYTES // 4
ENTRY_BYTES = 64
INJ_NONE, INJ_BITFLIP, INJ_STALE, INJ_SWAP4 = 0, 1, 2, 3


def pack_bytes(p: int) -> bytes:
    s = (SEED * (p + 1)) & 0xFFFFFFFF
    out = []
    for _ in range(PACK_WORDS):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        out.append(s)
    return struct.pack(f">{PACK_WORDS}I", *out)


def crc32(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


def fl64(b: bytes) -> tuple:
    """Fletcher-64 over big-endian 64-bit words: s1 += w; s2 += s1 (mod 2^64)."""
    w = np.frombuffer(b, dtype=">u8").astype(np.uint64)
    s1 = np.cumsum(w, dtype=np.uint64)  # uint64 arithmetic wraps mod 2^64
    return int(s1[-1]), int(s1.sum(dtype=np.uint64))


def sig16(b: bytes) -> tuple:
    """8 lanes x 16 bit: lane-wise sum mod 2^16 of every 16-byte vector (big-endian halfword lanes)."""
    h = np.frombuffer(b, dtype=">u2").astype(np.uint64).reshape(-1, 8)
    return tuple(int(x) & 0xFFFF for x in h.sum(axis=0, dtype=np.uint64))


def entry(b: bytes) -> bytes:
    s1, s2 = fl64(b)
    e = struct.pack(">IIQQ", crc32(b), 0, s1, s2) + struct.pack(">8H", *sig16(b))
    return e + b"\0" * (ENTRY_BYTES - len(e))


def inj_word(mode: int, pack: int) -> int:
    return {INJ_BITFLIP: 4096 + 17 * pack, INJ_STALE: 777, INJ_SWAP4: 1000}.get(mode, 0)


def inject(buf: bytearray, mode: int, pack: int) -> None:
    """Mirror of wc_inject() in wc_checks.h, in place on a bytearray."""
    i = inj_word(mode, pack)
    word = lambda k: struct.unpack_from(">I", buf, 4 * k)[0]
    put = lambda k, v: struct.pack_into(">I", buf, 4 * k, v & 0xFFFFFFFF)
    if mode == INJ_BITFLIP:
        put(i, word(i) ^ (1 << (pack + 3)))
    elif mode == INJ_STALE:
        put(i, word(i - 1))
    elif mode == INJ_SWAP4:
        a, c = word(i), word(i + 4)
        put(i, c)
        put(i + 4, a)


if __name__ == "__main__":
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    outdir.mkdir(parents=True, exist_ok=True)
    packs = [pack_bytes(p) for p in range(PACKS)]
    (outdir / "payload.bin").write_bytes(b"".join(packs))
    (outdir / "checks.bin").write_bytes(b"".join(entry(b) for b in packs))
    print(f"Wrote {PACKS * PACK_BYTES} payload bytes and {PACKS * ENTRY_BYTES} check bytes to {outdir}")
