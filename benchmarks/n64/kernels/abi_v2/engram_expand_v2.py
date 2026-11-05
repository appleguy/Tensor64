"""HOST candidate: expand 34-byte INT4 Engram rows for the 66-byte reader.

This conversion preserves codes and scale, without requantizing. It rejects
rows the existing reader would silently change by flushing FP16 subnormals.
"""


def expand_rows(blob: bytes) -> bytes:
    if not blob or len(blob) % 34:
        raise ValueError("expected a nonempty sequence of 34-byte rows")
    result = bytearray()
    for start in range(0, len(blob), 34):
        row = blob[start:start + 34]
        scale = int.from_bytes(row[32:34], "big")
        if scale & 0x8000 or (scale & 0x7c00) == 0x7c00:
            raise ValueError("scale must be finite and nonnegative")
        codes = [((byte >> shift) & 15) - 8
                 for byte in row[:32] for shift in (0, 4)]
        if (scale & 0x7c00) == 0 and any(codes):
            raise ValueError("zero or subnormal scale would change a nonzero row")
        result.extend(code & 255 for code in codes)
        result.extend(row[32:34])
    return bytes(result)
