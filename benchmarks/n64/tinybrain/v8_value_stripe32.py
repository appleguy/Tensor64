"""Lossless packing for an explicitly tagged V8 V stripe32 band.

The publisher owns the output sink. This module transforms one band in memory
and never changes a GGUF file, tensor location, or directory.
"""
from operator import index

COLS = 768
ROWS = 64
GROUPS = COLS // 32
STRIPE = 32
BLOCK = 34
BAND_BYTES = ROWS * GROUPS * BLOCK
VALUE_BANDS = 4
LAYOUT = "v8-v-q8_0-stripe32-v1"


def stripe_offset(row, group):
    """Band-relative offset of the original logical (row, K group)."""
    row, group = index(row), index(group)
    if not 0 <= row < ROWS or not 0 <= group < GROUPS:
        raise ValueError("invalid V band coordinate")
    stripe, lane = divmod(row, STRIPE)
    return ((stripe * GROUPS + group) * STRIPE + lane) * BLOCK


def native_offset(packed_offset):
    """Original band-relative offset of an aligned stripe32 record."""
    packed_offset = index(packed_offset)
    if not 0 <= packed_offset < BAND_BYTES or packed_offset % BLOCK:
        raise ValueError("invalid V stripe record offset")
    stripe_group, lane = divmod(packed_offset // BLOCK, STRIPE)
    stripe, group = divmod(stripe_group, GROUPS)
    return ((stripe * STRIPE + lane) * GROUPS + group) * BLOCK


def pack_band(native):
    """Return exactly 52,224 bytes from one unpadded native 64x768 band."""
    src = memoryview(native).cast("B")
    if len(src) != BAND_BYTES:
        raise ValueError(f"expected exactly {BAND_BYTES} native V bytes")
    packed = bytearray(BAND_BYTES)
    for dst in range(0, BAND_BYTES, BLOCK):
        at = native_offset(dst)
        packed[dst:dst + BLOCK] = src[at:at + BLOCK]
    return packed


def iter_packed_bands(native_value):
    """Yield (tensor-relative byte offset, packed bytes) for one V tensor."""
    src = memoryview(native_value).cast("B")
    if len(src) != VALUE_BANDS * BAND_BYTES:
        raise ValueError("expected one native 256x768 V tensor")
    for at in range(0, len(src), BAND_BYTES):
        yield at, pack_band(src[at:at + BAND_BYTES])
