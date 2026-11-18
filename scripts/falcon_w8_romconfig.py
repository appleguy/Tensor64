#!/usr/bin/env python3
"""Set the EverDrive homebrew SRAM header used by Falcon's crash log."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--savetype', choices=['sram256k'], required=True)
parser.add_argument('rom', type=Path)
args = parser.parse_args()
with args.rom.open('r+b') as rom:
    header = bytearray(rom.read(64))
    if len(header) != 64 or header[:4] != bytes.fromhex('80371240'):
        raise ValueError('expected a big-endian N64 ROM')
    header[0x3c:0x3e] = b'ED'
    header[0x3f] = (header[0x3f] & 15) | 0x30
    rom.seek(0)
    rom.write(header)
