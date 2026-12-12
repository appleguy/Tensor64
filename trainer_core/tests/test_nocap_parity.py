from __future__ import annotations

import torch

from experiments.t64_quality.qat_scales import set_qat_scale
from trainer_core.kernels import dispatch as D
from trainer_core.tests._tiny import pool


def _run(p, fn, x, idx, w, cap, qat, valid=None, **kw):
    p.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    y, dropped = fn(p, x, idx, w, cap, qat=qat, collect_stats=True, valid=valid, **kw)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(5))
    (y * g).sum().backward()
    return dict(y=y.detach().clone(), dx=x.grad.clone(),
                wgu=p.w_gate_up.grad.clone(), wdn=p.w_down.grad.clone(), dropped=dropped)


def _same(a, b, *keys, rtol=1e-4, atol=2e-6):
    for k in keys:
        torch.testing.assert_close(a[k], b[k], rtol=rtol, atol=atol, msg=k)


def _routing(e, n, probs):
    p = torch.as_tensor(probs, dtype=torch.float64)
    return torch.multinomial(p, n, replacement=True).view(-1, 1)


def _case(d, hidden, e, n, qat=False, m=4):
    p = pool(d, hidden, e)
    if qat:
        set_qat_scale(p, "q15")
    torch.manual_seed(11)
    x = torch.randn(n, d)
    w = torch.rand(n, 1)
    dists = {
        "even": [1.0] * e,
        "skew": [50.0] + [1.0] * (e - 1),
        "one": [1.0] + [1e-9] * (e - 1),
        "two": [1.0, 1.0] + [1e-9] * (e - 2),
    }
    for name, probs in dists.items():
        idx = _routing(e, n, probs)
        ref = _run(p, D.reference, x, idx, w, n, qat)  # capacity n = uncapped
        got = _run(p, D.nocap, x, idx, w, 1, qat, m=m)  # capacity is ignored
        _same(ref, got, "y", "dx", "wgu", "wdn")
        assert float(got["dropped"]) == 0.0, name


def test_nocap_parity_two_shapes_and_m_values():
    _case(16, 8, 4, 37, m=2)
    _case(16, 8, 4, 37, m=4)
    _case(16, 8, 4, 37, m=8)
    _case(32, 16, 5, 64, m=4)


def test_nocap_parity_with_q15_qat():
    _case(16, 8, 4, 40, qat=True, m=4)


def test_nocap_ignores_capacity_and_never_drops():
    p = pool(16, 8, 4)
    torch.manual_seed(3)
    n = 50
    x = torch.randn(n, 16)
    idx = _routing(4, n, [50.0, 1.0, 1.0, 1.0])
    w = torch.rand(n, 1)
    one = _run(p, D.nocap, x, idx, w, 1, False)
    wide = _run(p, D.nocap, x, idx, w, n, False)
    _same(one, wide, "y", "dx", "wgu", "wdn")
    assert float(one["dropped"]) == 0.0
    # the capped reference does drop here; that is the behaviour no-cap removes
    capped = _run(p, D.reference, x, idx, w, 2, False)
    assert float(capped["dropped"]) > 0.5


def test_nocap_falls_back_for_top2_and_valid_mask():
    p = pool(16, 8, 4)
    n = 20
    x = torch.randn(n, 16)
    idx = torch.randint(0, 4, (n, 1))
    w = torch.rand(n, 1)
    valid = torch.rand(n) > 0.2
    ref = _run(p, D.reference, x, idx, w, 3, False, valid=valid)
    got = _run(p, D.nocap, x, idx, w, 3, False, valid=valid)
    _same(ref, got, "y", "dx", "wgu", "wdn")
    idx2 = torch.randint(0, 4, (n, 2))
    w2 = torch.rand(n, 2)
    ref = _run(p, D.reference, x, idx2, w2, 3, False)
    got = _run(p, D.nocap, x, idx2, w2, 3, False)
    _same(ref, got, "y", "dx", "wgu", "wdn")


def test_nocap_plan_bounds_over_random_shapes():
    g = torch.Generator().manual_seed(9)
    for n in (1, 3, 7, 37, 64, 500):
        for e in (1, 2, 4, 10):
            for m in (1, 2, 4, 8):
                flat = torch.randint(0, e, (n,), generator=g)
                c, K, slot, inv, full, eid = D.nocap_plan(flat, e, torch.float32, m)
                assert c * m * e >= n
                assert int(slot.min()) >= 0 and int(slot.max()) < K * c
                assert int(inv.min()) >= 0 and int(inv.max()) <= n - 1
                assert int(full.sum()) == n
                assert torch.unique(slot).numel() == n  # top-1 slots are injective
                assert int(eid.min()) >= 0 and int(eid.max()) <= e - 1
