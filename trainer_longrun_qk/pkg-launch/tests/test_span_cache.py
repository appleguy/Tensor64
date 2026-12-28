"""Independent cache round trip on synthetic transposed S5 tensors."""
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.stream_klm import stored_kv
from training.longrun import L1


class Attention:
    def _attend(self, q, k, v, z, mask, gqa, qat=None):
        return q, k, v, z, mask, gqa, qat


def load_quantizer():
    spec = importlib.util.spec_from_file_location("cache_fixture_qat", L1 / "qat.py")
    quantizer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = quantizer
    spec.loader.exec_module(quantizer)
    return quantizer


def expected(x, mode):
    if mode == "fp16":
        return x.half().to(x.dtype)
    # Use the storage definition directly, independently of the QAT helper.
    rows = x.float().reshape(-1, 64)
    peaks = rows.abs().max(dim=1).values
    scale = torch.where(peaks > 0, (peaks / 127).half().float().clamp(min=2**-14), 1.)
    codes = (rows * scale.reciprocal()[:, None]).round().clamp(-127, 127).to(torch.int8)
    return (codes.float() * scale[:, None]).reshape_as(x).to(x.dtype)


@pytest.mark.parametrize("mode", ["kv8", "fp16"])
def test_cache_precision(mode):
    model = SimpleNamespace(Attention=Attention)
    layer = Attention()
    gen = torch.Generator().manual_seed(584)
    keys, values = [torch.randn((3, 6, 2, 64), generator=gen).bfloat16().transpose(1, 2)
                    for _ in range(2)]
    values[:, 0, 0] = 0
    keys[:, 0, 1] *= 2**-16
    keys[:, :, -1, 0] = 2**-26
    values[:, :, -1, 63] = -(2**-26)
    before = keys.clone(), values.clone()
    q = torch.zeros((3, 8, 6, 64), dtype=values.dtype)
    z, mask = object(), object()
    original = Attention._attend
    with stored_kv(model, mode, load_quantizer()) as stats:
        got = layer._attend(q, keys, values, z, mask, True)
        assert got[0] is q and got[3:] == (z, mask, True, None)
        for x, saved, y in zip((keys, values), before, got[1:3]):
            assert x.equal(saved)
            assert y.stride() == x.stride()
            assert y.equal(expected(x, mode))
            assert not y[:, :, -1].equal(x[:, :, -1])
    assert Attention._attend is original
    assert stats["kv_reads"] == 1 and stats["kv_lanes"] == keys.numel()
    assert stats["k_changed"] == (keys != got[1]).sum() > 0
    assert stats["v_changed"] == (values != got[2]).sum() > 0


def test_restores_after_failed_read():
    original = Attention._attend
    with pytest.raises(ValueError, match="Expected the native S5"):
        with stored_kv(SimpleNamespace(Attention=Attention), "fp16", None):
            Attention()._attend(None, None, None, None, None, False)
    assert Attention._attend is original
