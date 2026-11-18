"""The link evidence must require the boot and fast-lookup pointers, not a scan."""
import struct

import pytest

from benchmarks.n64.g3_champ16k_runtime_v1.link_lfm3_cart_fixture import ASSET, fixture_extent


def fixture():
    asset = b'T64TOKC1 candidate bytes'
    dfs = bytearray(1280)
    struct.pack_into('>II', dfs, 0, 24, 0xffffffff)
    dfs[8:21] = b'DragonFS 2.0\0'
    struct.pack_into('>I', dfs, 252, 768)
    struct.pack_into('>II', dfs, 256, 0, len(asset))
    dfs[264:264+len(ASSET)+1] = ASSET+b'\0'
    struct.pack_into('>I', dfs, 508, 512)
    dfs[512:512+len(asset)] = asset
    struct.pack_into('>6I', dfs, 768, 1, 1024, 0x0e0c8c98, 16 << 20, 512, len(asset))
    dfs[1024:1040] = ASSET+b'\0'
    rom = bytearray(0x4000)
    rom[:4] = bytes.fromhex('80371240')
    struct.pack_into('>4sIII', rom, 0x100, b'TOC0', 0x400, 64, 3)
    for i, name in enumerate((b'fixture.elf.stripped', b'fixture.elf.sym', b'fixture.dfs')):
        row = 0x110 + 64*i
        struct.pack_into('>I', rom, row, [0x600, 0x700, 0x4000][i])
        rom[row+4:row+4+len(name)] = name

    return rom, dfs, asset


def test_exact_toc_directory_and_fast_lookup():
    rom, dfs, asset = fixture()
    evidence = fixture_extent(bytes(rom+dfs), bytes(dfs), asset)
    assert evidence['asset_rom_offset'] == 0x4200
    assert evidence['asset_rom_end_exclusive'] == 0x4200+len(asset)


@pytest.mark.parametrize('target,off,value', [
    ('rom', 0x190, 0x4001),  # DFS is present but TOC does not point to it
    ('dfs', 508, 513),      # file entry points into the payload
    ('dfs', 784, 513),      # DFS fast lookup conflicts with the directory
    ('dfs', 788, 25),       # incorrect fast-lookup payload length
    ('dfs', 512, 0),        # payload integrity fails even if indexes agree
])
def test_fail_closed(target, off, value):
    rom, dfs, asset = fixture()
    struct.pack_into('>I', rom if target == 'rom' else dfs, off, value)
    with pytest.raises(ValueError):
        fixture_extent(bytes(rom+dfs), bytes(dfs), asset)
