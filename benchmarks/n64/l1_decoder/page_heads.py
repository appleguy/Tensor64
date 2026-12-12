"""Bind the first 32 bits of each populated PI page to the exact packaged media."""
import hashlib
import json
from pathlib import Path


def page_heads(capsule, manifest):
    layout = manifest["image"]
    if hashlib.sha256(capsule).hexdigest() != manifest["capsule"]:
        raise ValueError("capsule mismatch")
    rom_size = 64 << 20
    page = 1 << (15 + 2)
    heads = [0] * (rom_size // page)
    offset = 0
    last = 0
    for lo, hi in layout["segments"]:
        if not last <= lo < hi <= rom_size or (lo | hi) & 7:
            raise ValueError("invalid segment")
        for edge in range((lo + page - 1) & -page, hi, page):
            i = offset + edge - lo
            heads[edge // page] = int.from_bytes(capsule[i:i + 4], "big")
        offset += hi - lo
        last = hi
    if offset != len(capsule):
        raise ValueError("layout size")
    return heads


if __name__ == "__main__":
    values = page_heads(Path("capsule.bin").read_bytes(), json.loads(Path("manifest.json").read_bytes()))
    print("static const uint32_t page_heads[512] = {")
    for i in range(0, len(values), 8):
        print("  " + ", ".join(f"0x{x:08x}u" for x in values[i:i+8]) + ",")
    print("};")
