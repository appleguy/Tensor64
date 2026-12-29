"""In-place conversion of complete signed Q6 bands to/from fixed trailers."""

TILE_BYTES = 1680
TRAILER_OFFSET = 1664
BAND_BYTES = {1680 * (rows // 8) * slabs for rows, slabs in (
    (64, 2), (72, 3), (104, 3), (128, 3),
)}


def half_to_units(half: int) -> int | None:
    """Match t64_q6_scale_pack, including the negative-zero exclusion."""
    exp = (half >> 10) & 31
    fraction = half & 1023
    if exp > 6 or half == 0x8000:
        return None
    magnitude = (1024 + fraction) << (exp - 1) if exp else fraction
    units = -magnitude if half & 0x8000 else magnitude
    return units if -32768 <= units <= 32767 else None


def units_to_half(units: int) -> int:
    """Recover an original binary16 scale, e.g. for tied embedding gather."""
    magnitude = abs(units)
    shift = max(0, magnitude.bit_length() - 11)
    if (magnitude & ((1 << shift) - 1)) or not -32768 <= units <= 32767:
        raise ValueError("noncanonical Q6 fixed scale")
    significand = magnitude >> shift
    half = ((shift + 1) << 10) | (significand - 1024) if magnitude >= 1024 else magnitude
    return half | (0x8000 if units < 0 else 0)


def try_fixed_in_place(band: bytearray) -> bool:
    """Convert a complete HALF band. False preserves every byte and requires HALF."""
    if len(band) not in BAND_BYTES:
        raise ValueError("Q6 band length")
    offsets = range(TRAILER_OFFSET, len(band), TILE_BYTES)
    for offset in offsets:
        for at in range(offset, offset + 16, 2):
            if half_to_units(int.from_bytes(band[at:at + 2], "big")) is None:
                return False
    for offset in offsets:
        for at in range(offset, offset + 16, 2):
            units = half_to_units(int.from_bytes(band[at:at + 2], "big"))
            band[at:at + 2] = units.to_bytes(2, "big", signed=True)
    return True
