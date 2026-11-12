#!/usr/bin/env python3
"""Set the capture parameter outside the N64 boot checksum region."""
import argparse
from pathlib import Path
import struct

PARAM = 0x200000
SIZE = 0x220000
MODES = {"4k": 0, "64k": 1, "small": 2, "token": 3, "token-noprof": 4, "armload": 5, "clockbridge": 6, "armsettle": 7}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--initialize", action="store_true")
    a = p.parse_args()
    data = bytearray(a.source.read_bytes())
    if a.initialize:
        if len(data) > PARAM:
            p.error("built ROM overlaps parameter area")
        data.extend(bytes(SIZE - len(data)))
        data[0x210000:SIZE] = bytes((i & 255 for i in range(65536)))
    elif len(data) != SIZE or data[PARAM:PARAM+4] != b"T64P":
        p.error("not an initialized profiler ROM")
    struct.pack_into(">IIII", data, PARAM, 0x54363450, MODES[a.mode], 0, 0)
    a.output.write_bytes(data)

if __name__ == "__main__":
    main()
