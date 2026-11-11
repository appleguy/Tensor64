"""Patch idle-screen metadata into a temporary, uncompressed park ROM image."""

MAGIC = b"T64PARK1"
WIDTHS = (16, 16, 9, 9)


def patch_park_header(image: bytes, park_time: str, rom: str, sha8: str, result: str) -> bytes:
    """Return an image with bounded ASCII fields; never modify the pinned template."""
    if result not in ("OK", "FAIL", "CRASH", "UNKNOWN"):
        raise ValueError("invalid park result")
    fields = []
    for value, width in zip((park_time, rom, sha8, result), WIDTHS):
        raw = value.encode("ascii", "replace")
        raw = bytes(c if 32 <= c <= 126 else ord("?") for c in raw)
        fields.append(raw[:width - 1].ljust(width, b"\0"))
    offset = image.find(MAGIC)
    if offset < 0 or image.find(MAGIC, offset + 1) >= 0:
        raise ValueError("park ROM must contain exactly one metadata header")
    end = offset + len(MAGIC) + sum(WIDTHS)
    if end > len(image):
        raise ValueError("truncated park metadata header")
    return image[:offset + len(MAGIC)] + b"".join(fields) + image[end:]
