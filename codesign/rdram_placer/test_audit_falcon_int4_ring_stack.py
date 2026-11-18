import pytest

from audit_falcon_int4_ring_stack import BASE, RING_BYTES, walk


def test_wrap_happens_before_write_and_unused_tail_is_not_a_write():
    result = walk([RING_BYTES - 65536, 131072], 1, 32, 1)
    assert result["first_stack_intersection"] is None
    assert result["max_destination_end"] == hex(BASE + RING_BYTES - 65536)


def test_overlapping_write_counts_only_stack_bytes():
    result = walk([RING_BYTES - 65536, 64], 1, 32, 1)
    assert result["first_stack_intersection"] == {
        "cycle": 1, "descriptor": 2, "destination": ["0x807f0000", "0x807f0040"],
        "overlap_bytes": 64,
    }


@pytest.mark.parametrize("body,pins", [([0], 6), ([RING_BYTES + 1], 6), ([64], 33)])
def test_invalid_geometry_fails(body, pins):
    with pytest.raises(ValueError, match="invalid ring geometry"):
        walk(body, 1, pins, 1)
