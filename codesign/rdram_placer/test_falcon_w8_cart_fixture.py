import struct

import pytest

from falcon_w8_cart_fixture import BASE, Fixture, reader, verify


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return reader(tmp_path_factory.mktemp("fw8_cart"))


@pytest.fixture
def table():
    offsets = [0, 1, 257] + [257] * 32766
    return struct.pack(">32771I", 32768, 257, *offsets) + b"y" + bytes(range(256))


def test_odd_offsets_and_tail_padding(dll, table):
    report = verify(table, dll)
    assert report["caps"][48]["suppressed_long_pieces"] == 1
    assert report["caps"][256]["suppressed_long_pieces"] == 0
    assert report["caps"][256]["max_aligned_pi_bytes_per_piece"] >= 288


@pytest.mark.parametrize("base,extent", [
    (BASE + 1, None), (0x137ffff0, None), (0x13fdfff0, None), (BASE, 0xffffffff),
])
def test_reject_slot(dll, table, base, extent):
    fx = Fixture(dll, table, base, extent)
    assert not fx.valid and not fx.requests


def test_bad_offsets_and_bad_id(dll, table):
    broken = bytearray(table)
    struct.pack_into(">I", broken, 16, 258)
    fx = Fixture(dll, bytes(broken))
    assert fx.valid and fx.piece(1, 256) is None
    assert fx.piece(32768, 48) is None
    assert not fx.requests["rejected"]
