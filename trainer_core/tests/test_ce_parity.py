from __future__ import annotations

import torch

from trainer_core.kernels import cross_entropy as CE


def _grad(fn, logits, targets, vocab):
    x = logits.detach().clone().requires_grad_(True)
    loss = fn(x, targets, vocab)
    loss.backward()
    return float(loss.detach()), x.grad.clone()


def test_ce_parity_two_shapes():
    torch.manual_seed(0)
    for vocab, n in ((128, 64), (2048, 257)):
        logits = torch.randn(n, vocab, dtype=torch.float32)
        targets = torch.randint(0, vocab, (n,))
        a = _grad(CE.reference, logits, targets, vocab)
        b = _grad(CE.native, logits, targets, vocab)
        c = _grad(CE.chunked, logits, targets, vocab)
        assert abs(a[0] - b[0]) < 1e-5 and abs(a[0] - c[0]) < 1e-5
        torch.testing.assert_close(a[1], b[1], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a[1], c[1], rtol=1e-5, atol=1e-6)


def test_ce_accepts_bf16_logits():
    vocab, n = 512, 32
    logits = torch.randn(n, vocab, dtype=torch.bfloat16)
    targets = torch.randint(0, vocab, (n,))
    a = CE.reference(logits, targets, vocab)
    b = CE.native(logits, targets, vocab)
    assert abs(float(a) - float(b)) < 5e-2  # bf16 returns a bf16 scalar
