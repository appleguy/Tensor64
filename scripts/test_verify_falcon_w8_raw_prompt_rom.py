from hashlib import sha256
import struct

import pytest

from scripts.test_verify_falcon_w8_rom_bank import DATA, DFS, LOOKUP, MODEL, PATH, fixture
from scripts.verify_falcon_w8_raw_prompt_rom import ENCODER, verify


def verify_fixture(rom):
    return verify(rom, encoder_sha=sha256(MODEL).hexdigest(), encoder_bytes=len(MODEL))


def encoder_rom():
    rom = fixture()
    h = 0
    for byte in ENCODER[:-1]:
        h = (31 * h + byte) & 0xFFFFFFFF
    struct.pack_into(">2I", rom, LOOKUP + 8, h, len(ENCODER) << 20)
    rom[PATH:PATH+len(ENCODER)] = ENCODER
    return rom


def test_visible_exact_encoder_and_no_embedded_bank():
    result = verify_fixture(encoder_rom())
    assert result["encoder_rom_offset"] == DATA
    assert result["encoder_pi_end"] == hex(0x10000000 + DATA + len(MODEL))
    assert not result["model_weights_dfs_entry"]


def test_testfs_bank_is_not_raw_rom():
    with pytest.raises(ValueError, match="exposes model_weights"):
        verify_fixture(fixture())


def test_bad_bound_encoder():
    rom = encoder_rom()
    struct.pack_into(">I", rom, LOOKUP + 16, DATA - DFS + 1)
    with pytest.raises(ValueError, match="unsafe encoder extent"):
        verify_fixture(rom)


def test_wrong_bytes():
    rom = encoder_rom()
    rom[DATA] ^= 1
    with pytest.raises(ValueError, match="wrong linked encoder"):
        verify_fixture(rom)
