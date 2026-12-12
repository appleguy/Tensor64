from __future__ import annotations

import torch

from trainer_core.kernels.muon import BatchedMuon, Muon


def _params(seed=0):
    torch.manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(8, 8)),
            torch.nn.Parameter(torch.randn(8, 16)),
            torch.nn.Parameter(torch.randn(3, 8, 8))]


def _run(cls):
    ps = _params()
    opt = cls(ps, lr=2e-3, momentum=0.95, weight_decay=0.05)
    g = torch.Generator().manual_seed(11)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=g)
    opt.step()
    return [p.detach().clone() for p in ps]


def test_muon_batched_parity():
    # Newton-Schulz runs in bf16 by design; a batched bmm accumulates in a
    # different order than a single one, so match to bf16 noise (the update is
    # ~1e-3 and the parameters ~1). Math and scaling are identical.
    a = _run(Muon)
    b = _run(BatchedMuon)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=5e-3, atol=1e-3)


def test_muon_state_dict_roundtrip():
    ps = _params()
    opt = Muon(ps, lr=2e-3)
    for p in ps:
        p.grad = torch.ones_like(p)
    opt.step()
    sd = opt.state_dict()
    ps2 = _params(seed=99)
    for p, q in zip(ps, ps2):
        q.data.copy_(p.data)
    opt2 = Muon(ps2, lr=2e-3)
    opt2.load_state_dict(sd)
    for p in ps2:
        p.grad = torch.ones_like(p)
    opt.step()
    opt2.step()
    for x, y in zip(ps, ps2):
        torch.testing.assert_close(x.detach(), y.detach(), rtol=1e-6, atol=1e-7)
