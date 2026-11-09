import json
import numpy as np
import pytest
import torch

from experiments.g2b_sft_design.record_production_windows import record
from experiments.t64_quality.kd_loss_v1 import micro_sha


class Sampler:
    val = {'general': True}

    def __init__(self):
        self.i = 0

    def batch(self, size, device):
        x = torch.full((size, 256), self.i, dtype=torch.long, device=device)
        y = x.clone(); y[:, -1] = -100
        left = torch.full((size, 2), 7, dtype=torch.long, device=device)
        self.i += 1
        return x, y, left

    def val_batches(self, name, n, batch, device):
        yield self.batch(2, device)


def test_record_format_and_no_clobber(tmp_path):
    out = tmp_path / 'record'
    record(Sampler(), out, 1, 'a' * 64, 1996, 2)
    x = np.load(out / 'x.npy'); y = np.load(out / 'y.npy')
    assert x.shape == (32, 16, 256) and x.dtype == y.dtype == np.uint16
    assert y[0, 0, -1] == 65535 and np.load(out / 'y_len.npy')[0, 0] == 255
    assert np.load(out / 'left.npy').shape == (32, 16, 2)
    assert np.load(out / 'sha.npy')[0].tobytes() == micro_sha(x[0])
    assert np.load(out / 'val.npz')['general_x'].shape == (2, 256)
    assert json.loads((out / 'record_meta.json').read_text())['n_micro'] == 32
    with pytest.raises(FileExistsError):
        record(Sampler(), out, 1, 'a' * 64, 1996, 2)
