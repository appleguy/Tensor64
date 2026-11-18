import numpy as np
import pytest

from codesign.event_sim.falcon_w8_source_tick import Entry
from codesign.rdram_placer.audit_falcon_w8_cache import compare


def test_body_scale_and_padding():
    e = Entry(2, 32, 2, 1, 0, 72, 64, 1)
    codes = np.arange(-16, 16, dtype="i1").reshape(1, 32)
    base = np.array([[[0.125]]])
    scode = np.array([[[0x4321]]])
    scale = base * scode / 32767
    bank = codes.tobytes() + bytes(32) + bytes.fromhex("3000432100000000")
    assert compare(bank, e, codes, scale, base, scode) == dict(
        matrices=1, real_codes=32, real_group_metadata=1, padded_rows=1,
        padded_group_metadata=1, compared_bank_bytes=72)
    for i, field in ((0, "signed code"), (64, "binary16 row base"),
                     (67, "scale code"), (71, "padded row"), (34, "padded row")):
        bad = bytearray(bank)
        bad[i] ^= 1
        with pytest.raises(ValueError, match=field):
            compare(bad, e, codes, scale, base, scode)
    with pytest.raises(ValueError, match="effective scales"):
        compare(bank, e, codes, base, base, scode)


def test_head_across_slabs_and_groups():
    e = Entry(2, 64, 1, 2, 16, 72, 64, 2)
    codes = np.arange(-64, 64, dtype="i1").reshape(2, 64)
    scales = np.array([[[0.125]], [[0.25]]])
    bank = (bytes(16) + codes[0].tobytes() + bytes.fromhex("30007fff30007fff") +
            codes[1].tobytes() + bytes.fromhex("34007fff34007fff"))
    assert compare(bank, e, codes, scales, None, None)["real_group_metadata"] == 4
    with pytest.raises(ValueError, match="slab 1, group 1"):
        compare(bank[:-1] + b"\x00", e, codes, scales, None, None)
