"""Pure-Python wire contract for dense, signed INT3 8x64 matrix tiles.

Version 1 keeps a whole matrix's code stream first and its FP16 scales second.
Tiles traverse in column-tile-major, then row-tile-major order (matching the
existing INT4 exporter). Within a tile, each group of 8 columns stores three
bitplanes; each plane has one byte per output row. Bit 7 of a byte is the first
column in that group, bit 0 the last. The stored bit value is ``q + 4`` for
QAT's signed code ``q in [-4, 3]``. Plane order is least-significant to most-
significant. Thus one 8x64 tile uses 8 groups * 3 planes * 8 row bytes = 192
code bytes, followed by its 2-byte IEEE-754 binary16 scale in big-endian order.

The plane layout is intended for an RSP decoder using LPV to place each 8-row
byte mask into eight vector lanes. A proposed per-column decode uses three
VMUDL+VAND pairs to extract the group's selected bit, then five VADDs to form
the biased 3-bit value. That is 11 VU instructions per column plus three
SU LPVs per 8-column group: 728 instructions per 8x64 tile. The current
``rsp_gemv_i4v.S`` expands to 112 vector instructions for nibble unpacking per
tile (including 16 LQVs). These are source-derived instruction counts, not
physical timings; the dense format needs a new RSP decoder and a ``-4*sum(a)``
correction when accumulating biased codes. To avoid VMUDL clobbering a live
MAC accumulator, decode and retain all eight weight vectors for a column group
before its eight-column MAC chain. The SGI *Nintendo Ultra64 RSP Programmer's
Guide* (cover v1.1, internal Rev. 1.0) describes SU/VU issue pairing on printed
p. 39, four-cycle register results on p. 43, and LPV/SPV in its Vector Loads
and Stores discussion. This is documented architecture, not physical timing.
The assembled parent prototype stages four independent columns to respect
result hazards, and adds eight VXORs per tile for conservative LPV spacing.
At an assumed 62.5 MHz clock, 512 MACs / (736 decode + 64 MAC instructions)
gives a single-issue schedule ceiling of 40.0 million scalar MAC/s. Perfect
SU/VU pairing of loads gives a VU-only ceiling of 41.2 MMAC/s. Both exclude
scale/bias handling, accumulator combines, setup, stalls and DMA; neither is
a physical measurement or the performance of a deployed INT3 GEMV.

The wire data has no header or padding. Matrix dimensions and this format ID
must therefore be carried by the enclosing model/export manifest.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
import struct

FORMAT_ID = "tensor64.dense-int3-tiles.v1"
TILE_ROWS = 8
TILE_COLS = 64
TILE_CODES = TILE_ROWS * TILE_COLS
TILE_CODE_BYTES = 192
SCALE_BYTES = 2


def pack_weights_dense_int3_v1(src) -> bytes:
    """Optional NumPy adapter using the incumbent exporter's FP32 QAT rule.

    Quantize with FP32 scale=max(abs(tile))/3 before rounding scales to FP16.
    This is deliberately a separate format; no existing decoder is changed.
    """
    import numpy as np
    from experiments.t64_quality.export_tile_bits_v1 import tile_scales_f32
    matrix = np.asarray(src, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("matrix must be finite and 2D")
    rows, cols, rt, ct = _shape(*matrix.shape)
    scales = tile_scales_f32(matrix, 3)
    tiles = matrix.reshape(rt, 8, ct, 64).swapaxes(1, 2)
    quantized = np.clip(np.round(tiles / scales[:, :, None, None]), -4, 3)
    codes = quantized.swapaxes(1, 2).reshape(rows, cols).astype(np.int8)
    return pack_dense_int3_tiles_v1(codes.tolist(), scales.tolist())


def _shape(rows: int, cols: int) -> tuple[int, int, int, int]:
    if type(rows) is not int or type(cols) is not int:
        raise ValueError("rows and cols must be integers")
    if rows <= 0 or cols <= 0 or rows % TILE_ROWS or cols % TILE_COLS:
        raise ValueError("matrix dimensions must be positive multiples of 8x64")
    return rows, cols, rows // TILE_ROWS, cols // TILE_COLS


def packed_size(rows: int, cols: int) -> int:
    """Return total bytes: 3 bits/code plus one BE FP16 scale per 8x64 tile."""
    rows, cols, row_tiles, col_tiles = _shape(rows, cols)
    return rows * cols * 3 // 8 + row_tiles * col_tiles * SCALE_BYTES


def _matrix(value: Sequence[Sequence[object]], name: str) -> tuple[list[list[object]], int, int]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    result: list[list[object]] = []
    width: int | None = None
    for row in value:
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"{name} rows must be sequences")
        items = list(row)
        if width is None:
            width = len(items)
            if width == 0:
                raise ValueError(f"{name} rows must be non-empty")
        elif len(items) != width:
            raise ValueError(f"{name} must be rectangular")
        result.append(items)
    assert width is not None
    return result, len(result), width


def _half_bytes(scale: object) -> bytes:
    if isinstance(scale, bool):
        raise ValueError("tile scales must be finite positive numbers")
    try:
        value = float(scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("tile scales must be finite positive numbers") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("tile scales must be finite and positive")
    try:
        raw = struct.pack(">e", value)
    except (OverflowError, struct.error) as exc:
        raise ValueError("tile scale is not representable as finite FP16") from exc
    rounded = struct.unpack(">e", raw)[0]
    if not math.isfinite(rounded) or rounded <= 0.0:
        raise ValueError("tile scale underflows or is not finite in FP16")
    return raw


def pack_dense_int3_tiles_v1(
    codes: Sequence[Sequence[int]],
    tile_scales: Sequence[Sequence[float]],
) -> bytes:
    """Pack row-major signed codes and row-major tile scales into v1 bytes.

    ``codes`` has shape ``(rows, cols)``. ``tile_scales`` has shape
    ``(rows/8, cols/64)``. Inputs are copied and validated; no NumPy or PyTorch
    import is required. Scale values are rounded once to big-endian binary16.
    """
    code_rows, rows, cols = _matrix(codes, "codes")
    _, _, row_tiles, col_tiles = _shape(rows, cols)
    scale_rows, scale_row_count, scale_col_count = _matrix(tile_scales, "tile_scales")
    if (scale_row_count, scale_col_count) != (row_tiles, col_tiles):
        raise ValueError("tile_scales shape must be (rows/8, cols/64)")

    # Validate before constructing output so malformed input never yields a
    # partial payload.
    for row in code_rows:
        for code in row:
            if type(code) is not int or not -4 <= code <= 3:
                raise ValueError("each signed INT3 code must be an integer in [-4, 3]")
    half_scales = [[_half_bytes(scale) for scale in row] for row in scale_rows]

    code_data = bytearray()
    # This tile traversal matches the current exporter: column tile outermost,
    # then row tile. It is explicit and independent of host byte order.
    for col_tile in range(col_tiles):
        col_base = col_tile * TILE_COLS
        for row_tile in range(row_tiles):
            row_base = row_tile * TILE_ROWS
            for col_group in range(TILE_COLS // 8):
                group_base = col_base + col_group * 8
                for plane in range(3):
                    for local_row in range(TILE_ROWS):
                        byte = 0
                        for lane_col in range(8):
                            biased = code_rows[row_base + local_row][group_base + lane_col] + 4
                            bit = (biased >> plane) & 1
                            byte |= bit << (7 - lane_col)
                        code_data.append(byte)

    expected_code_bytes = rows * cols * 3 // 8
    if len(code_data) != expected_code_bytes:
        raise AssertionError("internal dense INT3 size error")
    # The wire contract stores every code tile first, then the complete scale
    # table. Accumulate it separately above, then order scales by tile traversal.
    ordered_scales = bytearray()
    for col_tile in range(col_tiles):
        for row_tile in range(row_tiles):
            ordered_scales.extend(half_scales[row_tile][col_tile])
    return bytes(code_data + ordered_scales)


def unpack_dense_int3_tiles_v1(
    blob: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
) -> tuple[list[list[int]], list[list[float]]]:
    """Decode v1 bytes to row-major signed codes and row-major FP16 scales.

    Returned scales are the exactly decoded binary16 values, promoted to
    Python floats. All malformed lengths and non-positive/non-finite scales
    are rejected.
    """
    rows, cols, row_tiles, col_tiles = _shape(rows, cols)
    try:
        data = memoryview(blob).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError("blob must be a contiguous bytes-like object") from exc
    expected = packed_size(rows, cols)
    if len(data) != expected:
        raise ValueError(f"blob size mismatch: expected {expected}, got {len(data)}")

    code_bytes = rows * cols * 3 // 8
    codes = [[0 for _ in range(cols)] for _ in range(rows)]
    scales = [[0.0 for _ in range(col_tiles)] for _ in range(row_tiles)]
    tile_index = 0
    code_offset = 0
    for col_tile in range(col_tiles):
        col_base = col_tile * TILE_COLS
        for row_tile in range(row_tiles):
            row_base = row_tile * TILE_ROWS
            # Recover the eight columns represented by each plane triplet.
            for col_group in range(TILE_COLS // 8):
                group_base = col_base + col_group * 8
                raw = [[0] * 8 for _ in range(TILE_ROWS)]
                for plane in range(3):
                    for local_row in range(TILE_ROWS):
                        byte = data[code_offset]
                        code_offset += 1
                        for lane_col in range(8):
                            raw[local_row][lane_col] |= ((byte >> (7 - lane_col)) & 1) << plane
                for local_row in range(TILE_ROWS):
                    for lane_col in range(8):
                        codes[row_base + local_row][group_base + lane_col] = raw[local_row][lane_col] - 4

            scale_offset = code_bytes + tile_index * SCALE_BYTES
            scale = struct.unpack_from(">e", data, scale_offset)[0]
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError("encoded tile scale must be finite and positive")
            scales[row_tile][col_tile] = scale
            tile_index += 1

    if code_offset != code_bytes:
        raise AssertionError("internal dense INT3 decode size error")
    return codes, scales
