"""Generate test-only oracle windows after validating the populated payload."""
import json
from pathlib import Path
import struct

from page_heads import page_heads


def window(payload, manifest, bus):
    offset = 0
    address = bus - 0x10000000
    for lo, hi in manifest["image"]["segments"]:
        if lo <= address - 128 and address + 128 <= hi:
            p = offset + address - lo
            return struct.unpack_from(">64I", payload, p - 128)
        offset += hi - lo
    raise ValueError("test span outside capsule")


if __name__ == "__main__":
    payload = Path("capsule.bin").read_bytes()
    manifest = json.loads(Path("manifest.json").read_bytes())
    heads = page_heads(payload, manifest)
    print("static const uint32_t window_words[3][64] = {")
    for bus in (0x12cc0000, 0x13c20000, 0x11c60000):
        words = window(payload, manifest, bus)
        if words[32] != heads[(bus - 0x10000000) >> 17]:
            raise ValueError("wrong page alignment")
        print("  {" + ", ".join(f"0x{x:08x}u" for x in words) + "},")
    print("};")
