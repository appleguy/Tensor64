"""Convert one native Q8_0 V band to the V6R/A RSP tile layout.

The input is 64 row-major rows of 24 GGUF Q8_0 blocks, each block
containing a little-endian binary16 scale followed by 32 signed codes.
The output has three 256-column slabs, eight eight-row tiles per slab;
each tile stores interleaved codes followed by the original scale bytes.
"""

ROWS = 64
GROUPS = 24
BLOCK = 34
TILE = 2176
BAND = ROWS * GROUPS * BLOCK
LAYOUT = "v6r-q8-64x768-slab8-le-half-v1"


def pack_band(native):
    """Return one 52,224-byte V6R band; reject partial or foreign shapes."""
    source = memoryview(native).cast("B")
    if len(source) != BAND:
        raise ValueError("expected one complete native Q8_0 64x768 band")
    out = bytearray(BAND)
    for slab in range(3):
        for tile in range(8):
            base = (slab * 8 + tile) * TILE
            for group in range(8):
                for lane in range(8):
                    block = ((tile * 8 + lane) * GROUPS + slab * 8 + group) * BLOCK
                    scale = base + 2048 + group * 16 + lane * 2
                    out[scale:scale + 2] = source[block:block + 2]
                    for col in range(32):
                        out[base + group * 256 + col * 8 + lane] = source[block + 2 + col]
    return bytes(out)
