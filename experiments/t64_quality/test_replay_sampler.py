"""ReplaySampler (train_t64cs.py --window-replay): replays recorded windows, maps 65535 -> -100, serves val.npz."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.t64_quality.train_t64cs import ReplaySampler


def _write(d: Path, n=5, B=4, S=8):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 8192, (n, B, S)).astype(np.uint16)
    y = rng.integers(0, 8192, (n, B, S)).astype(np.uint16)
    y[:, :, -2:] = 65535
    left = rng.integers(0, 8192, (n, B, 2)).astype(np.uint16)
    np.save(d / "x.npy", x), np.save(d / "y.npy", y), np.save(d / "left.npy", left)
    np.savez(d / "val.npz", general_x=x[0].astype(np.int64),
             general_y=np.where(y[0] == 65535, -100, y[0].astype(np.int64)).astype(np.int64), general_left=left[0].astype(np.int64))
    return x, y, left


def test_replay_matches_recording():
    with tempfile.TemporaryDirectory() as t:
        x, y, left = _write(Path(t))
        s, cpu = ReplaySampler(Path(t), 4), torch.device("cpu")
        assert list(s.val) == ["general"]
        for i in range(len(x)):
            xb, yb, lb = s.batch(4, cpu)
            assert (xb.numpy() == x[i]).all() and (lb.numpy() == left[i]).all()
            assert (yb[:, -2:] == -100).all() and (yb[:, :-2].numpy() == y[i][:, :-2]).all()
        with pytest.raises(RuntimeError):
            s.batch(4, cpu)
        s.set_state({"bit_generator": "PCG64"})  # live-sampler checkpoint state: ignored
        assert s.idx == len(x)
        s.set_state({"replay_idx": 2})
        assert s.state() == {"replay_idx": 2}
        vb = list(s.val_batches("general", 64, 3, cpu))
        assert sum(len(v[0]) for v in vb) == 4 and vb[0][1].min() == -100
        with pytest.raises(ValueError):
            ReplaySampler(Path(t), 5)
