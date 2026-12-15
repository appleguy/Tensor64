"""Append immutable stimulus at a fixed cartridge offset, beyond the boot program."""
from hashlib import sha256
from pathlib import Path
import sys
from gen_fixture import BOUNDARY, DEFAULT_CART_BASE, FIXTURE_SPAN, fixture_bytes


BASE = DEFAULT_CART_BASE
OFFSET = BASE - 0x10000000
SIZE = 0x400000
STIMULUS = "e22802cad2c2575d4ff364b7f3fd8691b6b20e0d14484bee6d3207b60a766562"
HEADER = b"PIB,START,1,E3fix-ceea59df,"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def validate(rom):
    need(len(rom) == SIZE and rom[:4] == b"\x80\x37\x12\x40", "not the four MiB big-endian ROM")
    need(HEADER in rom[:OFFSET] and BASE == 0x10200000 and BASE % BOUNDARY == 0, "probe identity")
    need(digest(rom[OFFSET:OFFSET + FIXTURE_SPAN]) == STIMULUS, "bad address or payload")
    need(not any(rom[OFFSET + FIXTURE_SPAN:]), "unexpected trailing data")


def image(program):
    need(0x1000 <= len(program) <= OFFSET and OFFSET + FIXTURE_SPAN <= SIZE, "program size")
    body = program.ljust(OFFSET, bytes(1)) + fixture_bytes(BASE)
    rom = body.ljust(SIZE, bytes(1))
    validate(rom)
    return rom


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    rom = image(source.read_bytes())
    dest.write_bytes(rom)
    print("PIB layout", digest(rom), digest(source.read_bytes()), STIMULUS)
