#!/usr/bin/env python3
"""Versioned, deterministic, read-only sector Engram store and trace replay.

PROTOTYPE ONLY. Values are deterministic dummy payloads, not learned vectors.
No SD hardware timing or model-quality improvement is measured here.
The address law matches T64CS ngram_slot_ids for normal uint16 token IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import tempfile
from typing import Sequence
import zlib

SECTOR_BYTES = 512
HEADERS = (2, 3)
MODEL_VOCAB_SIZE = 8192
MAGIC = b"T64ENG1\0"
VERSION = 1
FILE_HEADER = struct.Struct(">8sIIIIQ")  # 32 bytes, pad to one sector
RECORD_HEADER = struct.Struct(">QBBHI")  # fingerprint, head, order, len, CRC
H2 = (0x9E3779B1, 0x85EBCA77)
H3 = (0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)
MASK32 = 0xFFFFFFFF
EMPTY_SECTOR = bytes(SECTOR_BYTES)


def ngram_slot(gram: Sequence[int], slots_per_head: int) -> int:
    if len(gram) not in HEADERS or slots_per_head < 1:
        raise ValueError("invalid ngram/order or table capacity")
    if any(not 0 <= int(x) < 65536 for x in gram):
        raise ValueError("token IDs must fit uint16")
    multipliers = H2 if len(gram) == 2 else H3
    h = 0
    for token, mul in zip(gram, multipliers):
        h ^= (int(token) * mul) & MASK32
    return h % slots_per_head


def key_fingerprint(gram: Sequence[int]) -> int:
    """Distinct 64-bit exact-match guard, not a model embedding."""
    if len(gram) not in HEADERS:
        raise ValueError("only bi- and tri-grams are supported")
    raw = bytes([len(gram)]) + struct.pack(">" + "H" * len(gram), *gram)
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8,
                          person=b"T64engram").digest(), "big")


def make_payload(gram: Sequence[int], size: int = 256) -> bytes:
    """Deterministic dummy bytes; never fuse into a model as learned vectors."""
    if not 0 <= size <= SECTOR_BYTES - RECORD_HEADER.size:
        raise ValueError("invalid payload size")
    seed = struct.pack(">Q", key_fingerprint(gram))
    stream = b"".join(hashlib.sha256(seed + i.to_bytes(4, "big")).digest()
                      for i in range((size + 31) // 32))
    return stream[:size]


def pack_record(head: int, gram: Sequence[int], payload: bytes) -> bytes:
    if head not in HEADERS or len(gram) != head or len(payload) > SECTOR_BYTES - RECORD_HEADER.size:
        raise ValueError("invalid record dimensions")
    h = RECORD_HEADER.pack(key_fingerprint(gram), head, head, len(payload),
                           zlib.crc32(payload) & MASK32)
    return (h + payload).ljust(SECTOR_BYTES, b"\0")


def unpack_record(sector: bytes, head: int, gram: Sequence[int]) -> tuple[bool, bytes]:
    """Return (match, payload); empty or foreign keys never return data."""
    if len(sector) != SECTOR_BYTES:
        raise ValueError("truncated sector")
    if sector == EMPTY_SECTOR:
        return False, b""
    fp, saved_head, length_order, nbytes, checksum = RECORD_HEADER.unpack(
        sector[:RECORD_HEADER.size])
    if saved_head not in HEADERS or saved_head != length_order or nbytes > SECTOR_BYTES - RECORD_HEADER.size:
        raise ValueError("invalid/corrupt sector header")
    payload = sector[RECORD_HEADER.size:RECORD_HEADER.size + nbytes]
    if zlib.crc32(payload) & MASK32 != checksum:
        raise ValueError("Engram payload CRC mismatch")
    return saved_head == head and fp == key_fingerprint(gram), payload if (
        saved_head == head and fp == key_fingerprint(gram)) else b""


@dataclass
class BuildStats:
    input_ngrams: int = 0
    inserted: int = 0
    duplicates: int = 0
    collisions: int = 0


class SectorTable:
    """Sparse host builder; unallocated sectors are implicit zeros."""
    def __init__(self, slots_per_head: int):
        if not 1 <= slots_per_head <= 524287:
            raise ValueError("invalid slots per head")
        self.slots_per_head = slots_per_head
        self.rows: dict[tuple[int, int], bytes] = {}
        self.exact_keys: set[tuple[int, tuple[int, ...]]] = set()
        self.stats = BuildStats()

    def insert(self, gram: Sequence[int], payload: bytes | None = None) -> bool:
        gram = tuple(map(int, gram))
        h = len(gram)
        slot = ngram_slot(gram, self.slots_per_head)
        self.stats.input_ngrams += 1
        key = (h, gram)
        if key in self.exact_keys:
            self.stats.duplicates += 1
            return True
        loc = (h, slot)
        if loc in self.rows:
            self.stats.collisions += 1
            return False  # first writer wins; no silent replacement
        self.rows[loc] = pack_record(h, gram, make_payload(gram) if payload is None else payload)
        self.exact_keys.add(key)
        self.stats.inserted += 1
        return True

    def read_sector(self, head: int, slot: int) -> bytes:
        if head not in HEADERS or not 0 <= slot < self.slots_per_head:
            raise ValueError("sector address outside table")
        return self.rows.get((head, slot), EMPTY_SECTOR)

    def export(self, destination: Path, *, overwrite: bool = False) -> None:
        """Atomic sparse file, 512-byte aligned; never silently clobber."""
        destination = Path(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".engram-", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(FILE_HEADER.pack(MAGIC, VERSION, self.slots_per_head,
                                           SECTOR_BYTES, len(HEADERS), len(self.rows)))
                out.write(bytes(SECTOR_BYTES - FILE_HEADER.size))
                out.truncate(SECTOR_BYTES * (1 + self.slots_per_head * len(HEADERS)))
                for (head, slot), sector in sorted(self.rows.items()):
                    out.seek(SECTOR_BYTES * (1 + (head - 2) * self.slots_per_head + slot))
                    out.write(sector)
                out.flush()
                os.fsync(out.fileno())
            if destination.exists() and not overwrite:
                raise FileExistsError(destination)
            os.replace(temp, destination)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)


class SectorFile:
    """Read-only on-disk adapter; caller owns the file lifecycle."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.file = self.path.open("rb")
        try:
            header = self.file.read(FILE_HEADER.size)
            if len(header) != FILE_HEADER.size:
                raise ValueError("short engram header")
            magic, version, self.slots_per_head, width, heads, self.count = FILE_HEADER.unpack(header)
            if magic != MAGIC or version != VERSION or width != SECTOR_BYTES or heads != len(HEADERS):
                raise ValueError("incompatible Engram store")
            expected = SECTOR_BYTES * (1 + self.slots_per_head * heads)
            if self.slots_per_head < 1 or self.slots_per_head > 524287 or self.path.stat().st_size != expected:
                raise ValueError("invalid Engram geometry or file size")
        except BaseException:
            self.file.close()
            raise

    def read_sector(self, head: int, slot: int) -> bytes:
        if head not in HEADERS or not 0 <= slot < self.slots_per_head:
            raise ValueError("out-of-bounds external lookup")
        offset = SECTOR_BYTES * (1 + (head - 2) * self.slots_per_head + slot)
        self.file.seek(offset)
        sector = self.file.read(SECTOR_BYTES)
        if len(sector) != SECTOR_BYTES:
            raise ValueError("truncated Engram data")
        return sector

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
