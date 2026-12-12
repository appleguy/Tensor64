"""An optional two-column signed-byte residual for one R1 expert down plane.

The W4 pack is unchanged. A standalone 16-byte header and row-major byte
pairs form the complete numeric payload. Bind a patch to a pack by SHA-256
in the image manifest. Only the two signed activation codes, already present
for the W4 multiply, and the final Q6 accumulator are required at inference.
"""
from __future__ import annotations

import dataclasses
import struct
import zlib

import numpy as np

from .architecture import EXPERTS, EXPERT_FFN, LETTERS, WIDTH

_HEADER = struct.Struct(">4sBBBBHHI")
_MAGIC = b"C2Q6"
_SIZE = _HEADER.size + WIDTH * 2


@dataclasses.dataclass(frozen=True)
class ColumnPatch:
    letter: int
    expert: int
    columns: tuple[int, int]
    shift: int
    pairs: np.ndarray

    def __post_init__(self):
        i, j = self.columns
        if not (0 <= self.letter < len(LETTERS) and 0 <= self.expert < EXPERTS
                and 0 <= i < j < EXPERT_FFN and 1 <= self.shift <= 23):
            raise ValueError("invalid down-projection patch coordinates")
        if self.pairs.dtype != np.int8 or self.pairs.shape != (WIDTH, 2):
            raise ValueError("expected 512 pairs of signed bytes")
        # No externally owned mutable array may change a checked payload.
        frozen = np.frombuffer(self.pairs.tobytes(), dtype=np.int8).reshape(WIDTH, 2)
        object.__setattr__(self, "pairs", frozen)

    @property
    def name(self):
        return f"core.{self.letter}.down"

    @classmethod
    def fit(cls, letter, expert, columns, source, encoded):
        """Choose the smallest power-of-two unit whose rounded errors fit."""
        if source.shape != (WIDTH, EXPERT_FFN) or encoded.shape != source.shape:
            raise ValueError("patch requires one complete expert down projection")
        order = tuple(sorted(columns))
        if len(order) != 2 or not 0 <= order[0] < order[1] < EXPERT_FFN:
            raise ValueError("expected two distinct legal columns")
        residual = (np.asarray(source[:, order], dtype=np.float64) -
                    np.asarray(encoded[:, order], dtype=np.float64))
        for shift in range(23, 0, -1):
            codes = np.rint(np.ldexp(residual, 6 + shift))
            if np.all((codes >= -128) & (codes <= 127)):
                return cls(letter, expert, order, shift, codes.astype(np.int8))
        raise ValueError("non-finite residual or down-plane delta exceeds patch range")

    def encode(self) -> bytes:
        body = self.pairs.tobytes()
        header = _HEADER.pack(_MAGIC, 1, self.letter, self.expert, self.shift,
                              *self.columns, 0)
        crc = zlib.crc32(header[:12] + body)
        return header[:12] + struct.pack(">I", crc) + body

    @classmethod
    def decode(cls, blob: bytes):
        if len(blob) != _SIZE:
            raise ValueError("invalid patch byte length")
        magic, version, letter, expert, shift, a, b, crc = _HEADER.unpack_from(blob)
        data = blob[_HEADER.size:]
        if magic != _MAGIC or version != 1 or zlib.crc32(blob[:12] + data) != crc:
            raise ValueError("patch header or checksum mismatch")
        codes = np.frombuffer(data, dtype=np.int8).reshape(WIDTH,2)
        return cls(letter, expert, (a,b), shift, codes)

    def delta_q6(self, act):
        """Nearest integer Q6, ties toward positive infinity, one joint shift.

        |dot| <= 2 * 8192 * 128. With the rounding bias this fits int32.
        The subsequent addition to the W4 accumulator still needs a check.
        """
        if act.dtype != np.int16 or act.ndim != 2 or act.shape[1] != EXPERT_FFN:
            raise ValueError("bad activation shape or format")
        chosen = act[:, self.columns].astype(np.int32)
        if np.any(np.abs(chosen) > 8192):
            raise ValueError("invalid activation code")
        dot = chosen @ self.pairs.astype(np.int32).T
        return (dot + (1 << (self.shift - 1))) >> self.shift
