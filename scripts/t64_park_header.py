"""Patch idle-screen and workload metadata into uncompressed ROM images."""

import datetime as dt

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

WORKLOAD_HEADER_MAGIC = b"T64WORK1"
WORKLOAD_HEADER_SIZE = 72

def patch_workload_header(rom_bytes: bytearray, deploy_time: str = None, rom_name: str = None, sha8: str = None, result: str = None) -> bool:
    offset = rom_bytes.find(WORKLOAD_HEADER_MAGIC)
    if offset == -1:
        return False
    if deploy_time is None:
        deploy_time = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    if rom_name is None:
        rom_name = "workload"
    if sha8 is None:
        sha8 = "00000000"
    if result is None:
        result = "PENDING"
    dt_bytes = deploy_time.encode("ascii")[:19].ljust(20, b"\x00")
    rom_bytes_field = rom_name.encode("ascii")[:23].ljust(24, b"\x00")
    sha_bytes = sha8.encode("ascii")[:8].ljust(8, b"\x00")
    res_bytes = result.encode("ascii")[:11].ljust(12, b"\x00")
    payload = WORKLOAD_HEADER_MAGIC + dt_bytes + rom_bytes_field + sha_bytes + res_bytes
    if len(payload) != WORKLOAD_HEADER_SIZE:
        raise ValueError(f"invalid workload payload length {len(payload)}")
    rom_bytes[offset:offset + WORKLOAD_HEADER_SIZE] = payload
    return True
