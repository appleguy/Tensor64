from .falcon_w8_row_staging import reads, transport, verify_roundtrip
from .falcon_w8_source_tick import Entry
import pytest


def test_partial_tile_keeps_planes_separate_and_groups_in_order():
    e = Entry(6, 64, 3, 2, 16, 216, 192, 5)
    bank = bytes(i % 251 for i in range(448))
    requests = list(reads(e, 1, 1, 2))
    assert requests == [(264, 0, 64), (360, 64, 64), (428, 128, 8), (440, 136, 8)]
    tile = b"".join(bank[src:src + n] for src, _, n in requests)
    assert tile == bank[264:328] + bank[360:424] + bank[428:436] + bank[440:448]
    assert verify_roundtrip(bank, [e], 2) == 432  # includes padding row
    assert verify_roundtrip(bank, [e], 1) == 432
    assert list(reads(e, 0, 0, 3)) == [(16, 0, 216)]


def test_subsector_fragments_charge_repeated_sector_and_bounce():
    assert transport([(0, 0, 32), (508, 4, 4), (509, 12, 4)]) == dict(
        payload_bytes=40, commands=3, sector_bytes=2048, bounce_copy_bytes=40)
    with pytest.raises(ValueError, match="unaligned"):
        transport([(0, 4, 512)])


def test_out_of_slab_requests_rejected():
    e = Entry(6, 64, 3, 2, 16, 216, 192, 5)
    for slab, r, n in [(-1, 0, 1), (2, 0, 1), (0, -1, 1), (0, 2, 2), (0, 0, 0)]:
        with pytest.raises(ValueError, match="outside"):
            list(reads(e, slab, r, n))
