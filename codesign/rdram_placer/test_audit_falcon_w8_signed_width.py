import numpy as np
import pytest

from codesign.rdram_placer.audit_falcon_w8_signed_width import width_counts


def test_each_signed_boundary_and_exact_roundtrip():
    cases = []
    for width in range(1, 9):
        cases.append([-(1 << (width - 1)), (1 << (width - 1)) - 1] * 16)
    assert width_counts(np.asarray(cases, dtype=np.int8).tobytes()) == [1] * 8


@pytest.mark.parametrize("value,width", [(0, 1), (-1, 1), (1, 2), (-2, 2), (63, 7), (-65, 8)])
def test_width(value, width):
    counts = width_counts(np.full(32, value, dtype=np.int8).tobytes())
    assert counts == [int(i == width) for i in range(1, 9)]


@pytest.mark.parametrize("data", [b"", b"a" * 31, b"a" * 33])
def test_reject_partial_block(data):
    with pytest.raises(ValueError, match="whole"):
        width_counts(data)
