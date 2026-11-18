import base64
import struct

import numpy as np
import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_kd_smoke import grounded_offsets, unpack


def test_grounding_rejects_equal_length_mismatch():
    assert grounded_offsets(b'cat', b'car', b'car', {0: 0, 2: 1}, {0: 5, 2: 6}) == set()
    assert grounded_offsets(b'car', b'car', b'CAT', {0: 0}, {0: 5}) == set()


def test_grounding_intersects_unequal_token_boundaries():
    assert grounded_offsets(b'abc', b'abc', b'abc', {0: 0, 1: 1, 2: 2}, {0: 5, 2: 6}) == {0, 2}


def test_unpack_current_archive_layout_and_reject_truncation():
    blob = (
        struct.pack('<II', 1, 2) + b'd'
        + np.array([8, 17], dtype='<i4').tobytes()
        + np.arange(64, dtype='<i4').tobytes()
        + np.full(64, -3, dtype='<f2').tobytes()
    )
    entry = dict(id='d', blob=base64.b64encode(blob).decode())
    _, ids, top, lp = unpack(entry)
    assert ids == [8, 17] and top[1, 0] == 32 and lp[1, 31] == -3
    with pytest.raises(ValueError, match='invalid shard'):
        unpack({**entry, 'blob': base64.b64encode(blob[:-1]).decode()})
