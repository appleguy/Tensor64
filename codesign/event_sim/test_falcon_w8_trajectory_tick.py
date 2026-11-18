import struct

import pytest

from codesign.event_sim.falcon_w8_trajectory_tick import VOCAB, display_ranges, token_rows


def test_display_rounds_length_not_address_and_omits_long_piece():
    table, size = 128, 8 + (VOCAB + 1) * 4 + 128
    bank = bytearray(table + size)
    struct.pack_into(">2I", bank, 64, table, size)
    struct.pack_into(">2I", bank, table, VOCAB, 128)
    struct.pack_into(">4I", bank, table + 8, 3, 25, 85, 85)
    pool = table + 8 + (VOCAB + 1) * 4
    assert display_ranges(bank, 0) == (22, [(table + 8, 8, True), (pool + 3, 32, True)])
    assert display_ranges(bank, 1) == (60, [(table + 12, 8, True)])
    assert display_ranges(bank, 2) == (0, [(table + 16, 8, True)])
    with pytest.raises(ValueError, match="outside vocab"):
        display_ranges(bank, VOCAB)


def test_oracle_cannot_be_replaced_with_valid_looking_rows():
    with pytest.raises(ValueError, match="wrong W8 C-oracle"):
        token_rows("".join(f"{i} 0 00000000\n" for i in range(32)).encode())
