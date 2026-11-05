"""Experimental fail-closed wrapper for four-bit memory row export.

This policy rejects a nonzero binary32 row that the existing encoder would
erase completely. It is not an accepted ABI or a production integration.
"""
import numpy as np
from . import export_tile_bits_v2 as exporter


def pack_rows_strict(rows: np.ndarray) -> bytes:
    if not isinstance(rows, np.ndarray) or rows.dtype != np.dtype(np.float32):
        raise ValueError("rows must be a binary32 ndarray")
    blob = exporter.pack_rows_int4_fp16(rows)
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(rows.shape[0], 34)
    nonzero_input = np.any(rows != 0, axis=1)
    zero_codes = np.all(raw[:, :32] == 0x88, axis=1)
    if np.any(nonzero_input & zero_codes):
        raise ValueError("nonzero row quantizes to all-zero codes")
    return blob
