#!/usr/bin/env python3
"""SOL11 draft: trained Engram-v2 hash -> SD sector, plus INT4 row slot encoder.

This is NOT the original FP32/INT8 exporter, does not populate the SD card,
and does not read a checkpoint. Checkpoint-to-row population remains separate.
Only portable Python 3 standard-library dependencies.
"""
from __future__ import annotations

import math
import struct

HEADS = 4
ORDERS = (2, 3)
ROWS = (98317, 163841)
SENTINEL = 8192
BASE_LBA = 8192
ROW_DATA_BYTES = 34
ENTRY_BYTES = 128
SECTOR_BYTES = 512
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
SECTORS_PER_TABLE = tuple((r + 3) // 4 for r in ROWS)
TOTAL_SECTORS = 4 * sum(SECTORS_PER_TABLE)


def splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def multipliers(order: int, head: int, seed: int = 0) -> tuple[int, ...]:
    base = splitmix((seed << 16) ^ (order << 8) ^ head)
    out = []
    for i in range(order + 1):
        base = splitmix(base + i)
        out.append((base & MASK32) | 1)
    return tuple(out)


def index(order: int, head: int, gram: tuple[int, ...], seed: int = 0) -> int:
    assert order in ORDERS and 0 <= head < HEADS and len(gram) == order
    m = multipliers(order, head, seed)
    h = 0
    for t, factor in zip(gram, m):
        assert 0 <= t <= SENTINEL
        h ^= (t * factor) & MASK32
    h = (h ^ (h >> 15)) & MASK32
    h = (h * m[order]) & MASK32
    h ^= h >> 13
    return h % ROWS[ORDERS.index(order)]


def token_rows(tokens: list[int], pos: int) -> list[int]:
    assert 0 <= pos < len(tokens)
    out = []
    for order in ORDERS:
        left = [SENTINEL] * (order - 1)
        prefix = (left + tokens[:pos + 1])[-order:]
        for head in range(HEADS):
            out.append(index(order, head, tuple(prefix)))
    return out


def sector_address(table: int, row: int) -> tuple[int, int]:
    """Returns 512B sector LBA and 0..3 128B entry within sector."""
    assert 0 <= table < 8
    order_i, _head = divmod(table, HEADS)
    assert 0 <= row < ROWS[order_i]
    start = BASE_LBA + sum(HEADS * n for n in SECTORS_PER_TABLE[:order_i])
    start += (table % HEADS) * SECTORS_PER_TABLE[order_i]
    return start + row // 4, row % 4


def int4_row_slot(values: list[float]) -> bytes:
    """Pack 64 floats into 32 offset-binary nibble bytes, BE half scale + padding.

    Compute scale=max(max(abs(values))/7, 2^-14), round to FP16, then
    quantize against the *stored* rounded scale, ties-even, clipped [-8,7].
    """
    if len(values) != 64 or any(not math.isfinite(v) for v in values):
        raise ValueError("must supply 64 finite elements")
    scale = max(max(abs(float(v)) for v in values) / 7.0, 2.0**-14)
    try:
        scale_be = struct.pack(">e", scale)
    except OverflowError as e:
        raise ValueError("row scale overflow FP16") from e
    stored_scale = struct.unpack(">e", scale_be)[0]
    if not (math.isfinite(stored_scale) and stored_scale >= 2.0**-14):
        raise ValueError("row scale is not finite FP16 normal")
    q = [max(-8, min(7, round(float(v) / stored_scale))) for v in values]
    out = bytearray(ENTRY_BYTES)
    for i in range(32):
        out[i] = ((q[2 * i] + 8) << 4) | (q[2 * i + 1] + 8)
    out[32:34] = scale_be
    return bytes(out)


def unpack_row_slot(slot: bytes) -> list[float]:
    if len(slot) != ENTRY_BYTES:
        raise ValueError("slot must be 128 bytes")
    scale = struct.unpack(">e", slot[32:34])[0]
    return [(((slot[i//2] >> (4 if i%2==0 else 0)) & 15) - 8) * scale
            for i in range(64)]


def self_test() -> None:
    assert TOTAL_SECTORS == 262164
    assert BASE_LBA + TOTAL_SECTORS - 1 == 270355
    assert token_rows([42], 0) == [56089, 79140, 10761, 47031, 74538, 120814, 143903, 22484]
    assert token_rows([42, 43, 44], 2) == [10528, 60006, 24923, 40324, 139543, 38193, 99632, 32977]
    assert sector_address(0, 0) == (8192, 0)
    assert sector_address(7, ROWS[1]-1) == (270355, 0)
    for table in range(8):
        order = table // 4
        for row in (0, 1, 3, 4, ROWS[order] - 1):
            lba, slot = sector_address(table, row)
            assert BASE_LBA <= lba <= 270355 and 0 <= slot <= 3
    zeros = int4_row_slot([0.0] * 64)
    assert zeros[:32] == b"\x88" * 32
    assert zeros[32:34] == struct.pack(">e", 2.0**-14)
    assert zeros[34:] == b"\0" * 94
    assert unpack_row_slot(zeros) == [0.0] * 64
    sample = [((i % 16) - 8) / 128.0 for i in range(64)]
    row = int4_row_slot(sample)
    dequant = unpack_row_slot(row)
    scale = struct.unpack(">e", row[32:34])[0]
    assert all(abs(a-b) <= scale for a,b in zip(sample,dequant))
    assert len(row) == 128
    print("PASS: v2 seed-0 hash vectors, table LBAs, INT4 slot encode/decode")


if __name__ == "__main__":
    self_test()
