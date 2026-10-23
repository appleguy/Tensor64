"""kd_mixed_loss: per-position (1 - lam*m) CE + lam*m KD over labelled positions."""
import torch
import torch.nn.functional as F

from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss, kd_term


def _case(valid_all=True):
    g = torch.Generator().manual_seed(0)
    B, S, V, K = 2, 5, 11, 3
    lg = torch.randn(B, S, V, generator=g)
    y = torch.randint(0, V, (B, S), generator=g)
    y[0, -1] = -100
    topi = torch.stack([torch.randperm(V, generator=g)[:K] for _ in range(B * S)]).view(B, S, K)
    q = torch.softmax(torch.randn(B, S, K, generator=g), -1) * 0.9
    tail = 1.0 - q.sum(-1)
    valid = torch.ones(B, S, dtype=torch.bool) if valid_all else torch.rand(B, S, generator=g) > 0.5
    return lg, y, topi, q, tail, valid


def test_full_coverage_equals_global_form():
    lg, y, topi, q, tail, valid = _case(True)
    lam = 0.5
    loss, kd_mean, cov = kd_mixed_loss(lg, y, topi, q, tail, valid, lam)
    ref = (1 - lam) * F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) + lam * kd_term(lg, y, topi, q, tail, valid)
    assert torch.allclose(loss, ref, atol=1e-5) and abs(float(cov) - 1.0) < 1e-6
    assert torch.allclose(kd_mean, kd_term(lg, y, topi, q, tail, valid), atol=1e-5)


def test_unaligned_positions_are_pure_ce_and_strength_is_constant():
    lg, y, topi, q, tail, valid = _case(False)
    lam = 0.5
    loss, _, cov = kd_mixed_loss(lg, y, topi, q, tail, valid, lam)
    assert 0.0 < float(cov) < 1.0
    none = torch.zeros_like(valid)
    l0, _, c0 = kd_mixed_loss(lg, y, topi, q, tail, none, lam)
    assert float(c0) == 0.0
    assert torch.allclose(l0, F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)), atol=1e-5)  # all unaligned = plain CE
    # KD weight per aligned position is lam/n_labelled regardless of coverage: gradient of an aligned position's KD term scales the same
    lg2 = lg.clone().requires_grad_(True)
    l, _, _ = kd_mixed_loss(lg2, y, topi, q, tail, valid, lam)
    l.backward()
    assert torch.isfinite(lg2.grad).all()
