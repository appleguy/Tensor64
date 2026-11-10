#!/usr/bin/env python3
"""Place one identical 1 MiB pattern in SDRAM and the extended-ROM segment."""
import pathlib, sys
rom, dest = map(pathlib.Path, sys.argv[1:3])
readonly = len(sys.argv) == 4 and sys.argv[3] == "--read-only"
assert len(sys.argv) == 3 or readonly
code = rom.read_bytes()
assert len(code) <= 8 * 1024 * 1024
p = bytearray()
for i in range(1048576):
    x = (i * 0x9e3779b9 + 0x6d2b79f5) & 0xffffffff
    x ^= x >> 16
    x = (x * 0x85ebca6b) & 0xffffffff
    x ^= x >> 13
    p.append(x >> 24)
with dest.open('xb') as f:
    f.write(code)
    f.seek(8 * 1024 * 1024)
    f.write(p)
    if not readonly:
        f.seek(64 * 1024 * 1024)
        f.write(p)
