"""Portable, bounded four-voice / 24 Hz music state format.

A row is (P1, P2, TR, NO); 0 is REST, 1..127 are MIDI pitches.
NO pitch is a symbolic code (not necessarily a pitched note).
T64S is not the NES-MDB separated-score binary format.
"""
from __future__ import annotations
from pathlib import Path
import struct

VOICES = ("P1", "P2", "TR", "NO")
RATE = 24
MAGIC = b"T64S\x01"
MAX_STEPS = RATE * 600


def validate(rows):
    if not isinstance(rows, (list, tuple)) or not rows or len(rows) > MAX_STEPS:
        raise ValueError("invalid number of score steps")
    for row in rows:
        if len(row) != 4 or any(not isinstance(n, int) or n < 0 or n > 127 for n in row):
            raise ValueError("each score step must have four 7-bit note codes")


def save(path: Path, rows):
    validate(rows)
    path = Path(path)
    payload = bytes(v for row in rows for v in row)
    path.write_bytes(MAGIC + struct.pack("<I", len(rows)) + payload)


def load(path: Path):
    data = Path(path).read_bytes()
    if len(data) < 9 or data[:5] != MAGIC:
        raise ValueError("not a T64S v1 score")
    steps, = struct.unpack_from("<I", data, 5)
    if not 1 <= steps <= MAX_STEPS or len(data) != 9 + steps * 4:
        raise ValueError("invalid T64S length")
    return [tuple(data[i:i + 4]) for i in range(9, len(data), 4)]
