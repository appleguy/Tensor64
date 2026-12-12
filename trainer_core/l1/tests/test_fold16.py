"""Exact input domain of the experimental W4 pair path."""
import numpy as np
import pytest

from trainer_core.l1 import quant


def test_all_q6_input_codes_in_pairs():
    domain = np.arange(-8191, 8192, dtype=np.int16)
    act = np.stack([domain, domain[::-1]], axis=-1)
    got = quant.round_fold16(act)
    assert got.dtype == np.int16 and not np.shares_memory(got, act)
    np.testing.assert_array_equal(act[:, 1], domain[::-1])
    np.testing.assert_array_equal(got[:, 0], domain)
    np.testing.assert_array_equal(got[:, 1], 16 * np.rint(domain[::-1] / 16))
    with pytest.raises(quant.QuantError):
        quant.round_fold16(domain)
    with pytest.raises(quant.QuantError):
        quant.round_fold16(act.astype(np.int32))

