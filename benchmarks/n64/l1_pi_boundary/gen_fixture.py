"""Independent big-endian PI fixture generator using absolute cartridge addresses."""
import struct

SEED = 0x9E3779B9
CHUNK_BYTES = 65536
CHUNK_WORDS = CHUNK_BYTES // 4          # 16384
BOUNDARY = CHUNK_BYTES * 2              # 128 KiB PI page
PAGES = 4                               # 512 KiB probe region -> 3 interior boundaries
REGION_BYTES = PAGES * BOUNDARY         # 524288
FAR_OFF = 0x00100000                    # 1 MiB far page
FAR_BYTES = CHUNK_BYTES
FIXTURE_SPAN = FAR_OFF + FAR_BYTES      # 1114112 bytes, contiguous file

DEFAULT_CART_BASE = 0x10200000          # recipe-pinned, 128 KiB aligned


def chunk_stream(c: int):
    """The xorshift32 stream for chunk c (same recurrence as gen_payload.py in the repo)."""
    s = (SEED * (c + 1)) & 0xFFFFFFFF
    for _ in range(CHUNK_WORDS):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        yield s


def fixture_bytes(cart_base: int) -> bytes:
    data = bytearray()
    for o in range(0, FIXTURE_SPAN, CHUNK_BYTES):
        c = (cart_base + o) // CHUNK_BYTES
        data.extend(struct.pack(f">{CHUNK_WORDS}I", *chunk_stream(c)))
    return bytes(data)
