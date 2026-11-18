import zlib

import pytest

from codesign.event_sim.falcon_w8_source_tick import Entry
from codesign.rdram_placer.audit_falcon_w8_lossless import code_slabs, transport, verified_size


def test_strip_only_padding_and_metadata_in_original_group_order():
    a, b = bytes(range(32)), bytes(range(224, 256))
    pad = bytes(32)
    entry = Entry(2, 64, 2, 1, 3, 144, 128, 1)
    bank = b"hdr" + a + pad + b + pad + b"x" * 16
    assert list(code_slabs(bank, [entry])) == [a + b]
    with pytest.raises(ValueError, match="nonzero code"):
        list(code_slabs(bank[:35] + b"x" + bank[36:], [entry]))


def test_require_lossless_and_compute_shortfall():
    assert verified_size(b"abc", zlib.compress, zlib.decompress) > 0
    with pytest.raises(ValueError, match="round trip"):
        verified_size(b"abc", zlib.compress, lambda _: b"bad")
    assert transport(100, 20, 40)["shortfall_at_pi_reference_bytes"] == 40
    assert transport(15, 20, 40)["crossing_bytes_after_free_residency"] == 0
