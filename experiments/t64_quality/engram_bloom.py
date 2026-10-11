#!/usr/bin/env python3
"""Tiny read-only Engram presence index: false positives okay, false negatives not.

Uses double hashing over the stable 64-bit record fingerprint, k probes per
query, and no runtime writes. Precompute offline; pack into RDRAM if accepted
by the actual hybrid allocator. No N64 timing evidence exists yet.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Sequence

from experiments.t64_quality.engram_store import key_fingerprint

MAGIC = b"T64BLM1\0"
HEADER = struct.Struct(">8sIII")  # magic, bytes, probes, CRC32


@dataclass
class BloomStats:
    inserted: int = 0
    checks: int = 0
    rejects: int = 0


class GramBloom:
    def __init__(self, nbytes: int, hashes: int = 5, *, raw: bytes | None = None):
        if nbytes < 1 or nbytes > 512 * 1024 or hashes < 1 or hashes > 12:
            raise ValueError("invalid Bloom geometry")
        if raw is not None and len(raw) != nbytes:
            raise ValueError("invalid Bloom bytes")
        self.nbytes = nbytes
        self.hashes = hashes
        self.bits = bytearray(raw) if raw is not None else bytearray(nbytes)
        self.stats = BloomStats()

    def indexes(self, gram: Sequence[int]):
        fingerprint = key_fingerprint(gram)
        lo = fingerprint & 0xFFFFFFFF
        hi = ((fingerprint >> 32) | 1) & 0xFFFFFFFF
        # Ensure probes remain deterministic across Python/host/N64.
        total_bits = self.nbytes * 8
        for i in range(self.hashes):
            yield (lo + i * hi) % total_bits

    def insert(self, gram: Sequence[int]):
        for index in self.indexes(gram):
            self.bits[index >> 3] |= 1 << (index & 7)
        self.stats.inserted += 1

    def might_contain(self, gram: Sequence[int]) -> bool:
        self.stats.checks += 1
        for index in self.indexes(gram):
            if (self.bits[index >> 3] & (1 << (index & 7))) == 0:
                self.stats.rejects += 1
                return False
        return True

    def to_bytes(self) -> bytes:
        import zlib
        payload = bytes(self.bits)
        return HEADER.pack(MAGIC, self.nbytes, self.hashes,
                           zlib.crc32(payload) & 0xFFFFFFFF) + payload

    @classmethod
    def from_bytes(cls, encoded: bytes) -> "GramBloom":
        import zlib
        if len(encoded) < HEADER.size:
            raise ValueError("short Bloom image")
        magic, size, hashes, crc = HEADER.unpack(encoded[:HEADER.size])
        raw = encoded[HEADER.size:]
        if magic != MAGIC or size != len(raw) or (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
            raise ValueError("incompatible/corrupt Bloom image")
        return cls(size, hashes, raw=raw)


def build_bloom(table, nbytes: int, hashes: int = 5) -> GramBloom:
    b = GramBloom(nbytes=nbytes, hashes=hashes)
    for head, gram in sorted(table.exact_keys):
        b.insert(gram)
    return b
