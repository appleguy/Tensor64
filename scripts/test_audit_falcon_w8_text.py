import struct

import pytest

from scripts.audit_falcon_w8_text import PROMPT_RECORD, check_pieces


def fixture(piece=b'g'):
    vocab, tok = 32768, 256
    pool = tok + 8 + (vocab + 1) * 4
    prompt = pool + len(piece)
    logical = prompt + 2 * PROMPT_RECORD + 16
    bank = bytearray(logical)
    bank[:8] = b"T64FHW01"
    struct.pack_into(">3I", bank, 8, 1, logical, vocab)
    struct.pack_into(">6I", bank, 64, tok, prompt - tok, prompt, 2, 11, 228)
    struct.pack_into(">2I", bank, tok, vocab, len(piece))
    struct.pack_into(f">{vocab + 1}I", bank, tok + 8, 0, *([len(piece)] * vocab))
    bank[pool:prompt] = piece
    rec = prompt + PROMPT_RECORD
    bank[rec:rec+7] = b'Gravity'
    struct.pack_into(">15I", bank, rec + 48, 14, *range(1, 15))
    lines = ["T64BENCH,SMOL_PROMPT,index=1,tokens=14,label=Gravity"] + [
        f"T64BENCH,SMOL_TOKEN,n={i},id=0,pos={14+i},logit_milli=0,hex={piece.hex()}"
        for i in range(32)
    ]
    return bank, lines, list(range(1, 15))


def test_ascii_and_nonascii_are_distinct_guest_buffer_cases():
    assert check_pieces(*fixture())["guest_buffer_changed"] is False
    got = check_pieces(*fixture("é".encode()))
    assert got["guest_buffer_changed"] is True
    assert got["emitted_bytes"] == got["guest_buffer_bytes"] == 64
    assert got["emitted_utf8_sha256"] != got["reconstructed_guest_buffer_sha256"]


def test_logged_hex_is_checked_even_when_ids_unchanged():
    bank, lines, ids = fixture()
    lines[4] = lines[4].replace("hex=67", "hex=66")
    with pytest.raises(ValueError, match="token bytes differ at row 3"):
        check_pieces(bank, lines, ids)


def test_prompt_contents_and_bank_extent_are_checked():
    bank, lines, ids = fixture()
    with pytest.raises(ValueError, match="prompt IDs"):
        check_pieces(bank, lines, ids[::-1])
    struct.pack_into(">I", bank, 68, len(bank))
    with pytest.raises(ValueError, match="extents"):
        check_pieces(bank, lines, ids)
