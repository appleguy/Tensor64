from __future__ import annotations

import torch

from experiments.t64_quality.qat_scales import set_qat_scale
from trainer_core.kernels import dispatch as D
from trainer_core.tests._tiny import pool


def _run(p, fn, x, idx, w, cap, qat, valid=None):
    p.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    y, dropped = fn(p, x, idx, w, cap, qat=qat, collect_stats=True, valid=valid)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(5))
    (y * g).sum().backward()
    return dict(y=y.detach().clone(), dx=x.grad.clone(),
                wgu=p.w_gate_up.grad.clone(), wdn=p.w_down.grad.clone(), dropped=dropped)


def _same(a, b, *keys, rtol=1e-5, atol=1e-6):
    for k in keys:
        torch.testing.assert_close(a[k], b[k], rtol=rtol, atol=atol, msg=k)


def _case(d, hidden, e, n, cap, qat):
    p = pool(d, hidden, e)
    if qat:
        set_qat_scale(p, "q15")
    torch.manual_seed(7)
    x = torch.randn(n, d)
    idx = torch.randint(0, e, (n, 1))
    w = torch.rand(n, 1)
    ref = _run(p, D.reference, x, idx, w, cap, qat)
    fast = _run(p, D.fast, x, idx, w, cap, qat)
    _same(ref, fast, "y", "dx", "wgu", "wdn")
    torch.testing.assert_close(ref["dropped"], fast["dropped"])
    return ref, fast


def test_dispatch_parity_two_shapes():
    ref, fast = _case(16, 8, 4, 37, 5, qat=False)
    assert 0 < ref["dropped"] < 1  # some expert overflows capacity
    _case(32, 16, 5, 64, 9, qat=False)


def test_dispatch_parity_with_q15_qat():
    _case(16, 8, 4, 40, 4, qat=True)


def test_dispatch_parity_overflow_all_to_one_expert():
    p = pool(16, 8, 4)
    n = 50
    x = torch.randn(n, 16)
    idx = torch.zeros(n, 1, dtype=torch.long)
    w = torch.rand(n, 1)
    ref = _run(p, D.reference, x, idx, w, 2, False)
    fast = _run(p, D.fast, x, idx, w, 2, False)
    _same(ref, fast, "y", "dx", "wgu", "wdn")
    assert fast["dropped"] > 0.5


def test_fast_falls_back_for_valid_mask_and_top2():
    p = pool(16, 8, 4)
    n = 20
    x = torch.randn(n, 16)
    idx = torch.randint(0, 4, (n, 1))
    w = torch.rand(n, 1)
    valid = torch.rand(n) > 0.2
    ref = _run(p, D.reference, x, idx, w, 3, False, valid=valid)
    fast = _run(p, D.fast, x, idx, w, 3, False, valid=valid)
    _same(ref, fast, "y", "dx", "wgu", "wdn")
    idx2 = torch.randint(0, 4, (n, 2))
    w2 = torch.rand(n, 2)
    ref = _run(p, D.reference, x, idx2, w2, 3, False)
    fast = _run(p, D.fast, x, idx2, w2, 3, False)
    _same(ref, fast, "y", "dx", "wgu", "wdn")


def test_plan_indices_are_unique_and_in_range():
    """The Xid 31 question: no out-of-range index, and no duplicate kept slot."""
    torch.manual_seed(0)
    for _ in range(300):
        e = int(torch.randint(1, 9, (1,)))
        n = int(torch.randint(1, 300, (1,)))
        cap = int(torch.randint(1, 40, (1,)))
        idx = torch.randint(0, e, (n,))
        slot, mk, inv, mf, keep = D._plan(idx, e, cap, torch.float32)
        assert slot.shape == (n,) and inv.shape == (e * cap,) and mf.shape == (e * cap, 1)
        assert int(slot.min()) >= 0 and int(slot.max()) <= e * cap - 1
        assert int(inv.min()) >= 0 and int(inv.max()) <= n - 1
        kept = slot[keep]
        assert kept.unique().numel() == kept.numel(), "duplicate kept slot"
        assert torch.equal(inv[kept], torch.arange(n)[keep])
        if not bool(keep.any()):
            assert not bool(mf.any())
