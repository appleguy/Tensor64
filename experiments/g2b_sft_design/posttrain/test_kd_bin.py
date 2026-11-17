import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kd_bin import read_bin, write_bin


def rec(n, k=32, seed=0):
    g = np.random.default_rng(seed)
    return (g.integers(0, 65000, n, dtype=np.int32), g.integers(0, 65000, (n, k), dtype=np.int32),
            g.normal(-3, 1, (n, k)).astype(np.float16))


def test_roundtrip(tmp_path):
    src = {'doc_a': rec(5), 'dóc_b': rec(1, seed=1)}
    p = tmp_path / 'x.top32.bin'
    write_bin(p, src)
    got = read_bin(p)
    assert set(got) == set(src)
    for i in src:
        for x, y in zip(src[i], got[i]):
            assert x.shape == y.shape and (x == y).all()
    assert got['doc_a'][1].shape == (5, 32) and got['doc_a'][2].dtype == np.float16


def test_truncated_raises(tmp_path):
    p = tmp_path / 'x.bin'
    write_bin(p, {'d': rec(4)})
    p.write_bytes(p.read_bytes()[:-10])
    with pytest.raises(ValueError):
        read_bin(p)
