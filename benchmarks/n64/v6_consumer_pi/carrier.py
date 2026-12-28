"""Emit and verify the exact big-endian ROM carrier."""
from pathlib import Path
import struct
import sys

offset = 0x81000
words = [(i*0x9e3779b9 & 0xffffffff) ^ 0xe1247a55 for i in range(16384)]
data = struct.pack(">16384I", *words)
if len(sys.argv) == 1:
    sys.stdout.buffer.write(data)
else:
    rom = Path(sys.argv[1]).read_bytes()
    assert len(rom) >= offset + len(data)
    assert rom[offset:offset+len(data)] == data and rom.count(data) == 1
    for n in (0,28416,18944,26880,65536):
        digest = 2166136261
        for i, word in enumerate(words):
            digest = ((digest ^ (word if i < n//4 else word ^ 0xffffffff))*16777619)&0xffffffff
        print(f"bytes={n} digest=0x{digest:08x}")
    print(f"carrier=0x{offset:08x}..0x{offset+len(data):08x} rom_bytes={len(rom)}")
