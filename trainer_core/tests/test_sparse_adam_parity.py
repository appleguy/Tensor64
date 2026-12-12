from __future__ import annotations

import torch

from trainer_core.kernels.sparse_adam import SparseTableAdam, StackedSparseAdam


def _tables(seed=0, rows=(64, 97), dh=8, n=4):
    torch.manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(r, dh)) for r in rows[:n]]


def _sparse_grad(t, seed, frac=0.2):
    g = torch.Generator().manual_seed(seed)
    rows = t.shape[0]
    k = max(1, int(rows * frac))
    ix = torch.randperm(rows, generator=g)[:k].sort().values
    vals = torch.randn(k, t.shape[1], generator=g)
    return torch.sparse_coo_tensor(ix.unsqueeze(0), vals, size=t.shape).coalesce()


def test_sparse_adam_parity_three_steps():
    a, b = _tables(), _tables()
    ref, fast = SparseTableAdam(a), StackedSparseAdam(b)
    for step in range(3):
        for i, (ta, tb) in enumerate(zip(a, b)):
            ta.grad = _sparse_grad(ta, step * 10 + i)
            tb.grad = ta.grad.clone()
        ref.step(1e-3)
        fast.step(1e-3)
    assert ref.step_n == fast.step_n == 3
    for ta, tb in zip(a, b):
        torch.testing.assert_close(ta.detach(), tb.detach(), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(torch.cat(ref.m), fast.m, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(torch.cat(ref.v), fast.v, rtol=1e-6, atol=1e-7)


def test_state_dict_roundtrip_matches():
    a, b = _tables(), _tables()
    ref, fast = SparseTableAdam(a), StackedSparseAdam(b)
    for ta, tb in zip(a, b):
        ta.grad = _sparse_grad(ta, 3)
        tb.grad = ta.grad.clone()
    ref.step(2e-3)
    fast.step(2e-3)
    sd_ref = ref.state_dict(5)
    sd_fast = fast.state_dict(5)
    assert sd_ref["step_n"] == sd_fast["step_n"] == 1
    assert len(sd_ref["m"]) == len(sd_fast["m"]) == len(a)
    ref2 = SparseTableAdam(_tables(seed=9))
    fast2 = StackedSparseAdam(_tables(seed=9))
    ref2.load_state_dict(sd_ref)
    fast2.load_state_dict(sd_fast)
    for ta, tb in zip(a, ref2.tables):
        ta.grad = _sparse_grad(ta, 4)
        tb.grad = ta.grad.clone()
    for ta, tb in zip(b, fast2.tables):
        ta.grad = _sparse_grad(ta, 4)
        tb.grad = ta.grad.clone()
    ref2.step(1e-3)
    fast2.step(1e-3)
    for ta, tb in zip(ref2.tables, fast2.tables):
        torch.testing.assert_close(ta.detach(), tb.detach(), rtol=1e-5, atol=1e-6)
