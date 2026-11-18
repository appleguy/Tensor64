import hashlib
import struct

import pytest

from scripts.verify_falcon_w8_rom_bank import NAME, verify

TOC, DFS = 0x1000, 0x1200
DATA, LOOKUP, PATH = (DFS + i for i in (0x200, 0x400, 0x500))
MODEL = b"fixture bank bytes"


def fixture():
    rom = bytearray(DFS + 0x800)
    rom[:4] = b"\x80\x37\x12\x40"
    struct.pack_into(">4s4I", rom, TOC, b"TOC0", 0x100, 32, 1, DFS)
    rom[TOC+20:TOC+20+9] = b"model.dfs"
    struct.pack_into(">2I13s", rom, DFS, 24, 0xFFFFFFFF, b"DragonFS 2.0\0")
    struct.pack_into(">I", rom, DFS + 252, LOOKUP - DFS)
    rom[DATA:DATA+len(MODEL)] = MODEL
    struct.pack_into(">6I", rom, LOOKUP, 1, PATH - DFS, 0x53D4617E,
                     len(NAME) << 20, DATA - DFS, len(MODEL))
    rom[PATH:PATH+len(NAME)] = NAME
    return rom


def check(rom):
    return verify(rom, hashlib.sha256(MODEL).hexdigest(), len(MODEL))


def test_lookup():
    result = check(fixture())
    assert result["bank_rom_offset"] == DATA
    assert result["bank_bytes"] == len(MODEL)


def test_unreferenced_exact_bank_copy_does_not_pass():
    rom = fixture()
    rom[-len(MODEL):] = MODEL
    rom[DATA] ^= 1
    with pytest.raises(ValueError, match="differs"):
        check(rom)


@pytest.mark.parametrize(("position", "msg"), [
    (0, "Z64"), (TOC, "missing ROMPAK"), (TOC + 16, "invalid TOC entry"),
    (DFS + 8, "DragonFS 2.0"), (DFS + 252, "lookup extent"),
    (LOOKUP + 3, "lookup header"), (LOOKUP + 11, "model_weights"),
    (LOOKUP + 23, "bank extent"), (PATH, "model_weights"),
])
def test_corrupt_routing_rejected(position, msg):
    rom = fixture()
    rom[position] ^= 0x80
    with pytest.raises(ValueError, match=msg):
        check(rom)


def test_first_toc_rules_even_if_other_copy_is_valid():
    rom = fixture()
    rom[TOC+0x40:TOC+0x40+52] = rom[TOC:TOC+52]
    rom[TOC+8:TOC+12] = b"\0" * 4
    with pytest.raises(ValueError, match="TOC extent"):
        check(rom)
