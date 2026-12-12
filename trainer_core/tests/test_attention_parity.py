from __future__ import annotations

import torch
import torch.nn as nn

from experiments.t64_quality.qat_scales import set_qat_scale
from experiments.t64_quality.t64cs_hybrid import attn_mask_for
from trainer_core.kernels import attention as A
from trainer_core.model import build_model
from trainer_core.tests._tiny import TINY_ARCH


def _model(qat=False):
    torch.manual_seed(0)
    m = build_model(TINY_ARCH, vocab=128)
    attn = m.blocks[0].attn
    if qat:
        set_qat_scale(m, "q15")
    return m, attn


def _run(fn, attn, x, cos, sin, qat, kv=None, gate=None, mask=None):
    for p in list(attn.parameters()) + ([gate.weight] if gate is not None else []) + \
             ([x] if x.is_leaf else []):
        p.grad = None
    x = x.detach().clone().requires_grad_(True)
    out, kv_out = fn(attn, x, cos, sin, qat, kv, gate, mask)
    g = torch.randn(out.shape, generator=torch.Generator().manual_seed(5))
    (out * g).sum().backward()
    grads = {n: (p.grad.clone() if p.grad is not None else None)
             for n, p in attn.named_parameters()}
    return out.detach().clone(), x.grad.clone(), grads, kv_out


def _cmp(a, b, rtol=1e-5, atol=1e-6):
    torch.testing.assert_close(a[0], b[0], rtol=rtol, atol=atol)
    torch.testing.assert_close(a[1], b[1], rtol=rtol, atol=atol)
    for k in a[2]:
        if a[2][k] is None:
            assert b[2][k] is None, k
        else:
            torch.testing.assert_close(a[2][k], b[2][k], rtol=rtol, atol=atol, msg=k)


def _inputs(m):
    b, s = 2, 16
    x = torch.randn(b, s, 64)
    cos, sin = m.rope(s, torch.device("cpu"))
    return x, cos, sin


def test_attention_parity_causal_and_mask():
    m, attn = _model()
    x, cos, sin = _inputs(m)
    _cmp(_run(A.reference, attn, x, cos, sin, False), _run(A.fast, attn, x, cos, sin, False))
    ids = torch.randint(0, 128, (2, 16))
    mask = attn_mask_for(ids, 0, 0)
    _cmp(_run(A.reference, attn, x, cos, sin, False, mask=mask),
         _run(A.fast, attn, x, cos, sin, False, mask=mask))


def test_attention_parity_qat():
    m, attn = _model(qat=True)
    x, cos, sin = _inputs(m)
    _cmp(_run(A.reference, attn, x, cos, sin, True), _run(A.fast, attn, x, cos, sin, True),
         rtol=1e-4, atol=1e-5)


def test_attention_parity_gate_and_shared_kv():
    m, attn = _model()
    x, cos, sin = _inputs(m)
    gate = nn.Linear(64, attn.n_heads, bias=False)
    torch.manual_seed(3)
    with torch.no_grad():
        gate.weight.normal_(0, 0.1)
    _cmp(_run(A.reference, attn, x, cos, sin, False, gate=gate),
         _run(A.fast, attn, x, cos, sin, False, gate=gate))

    # kv path: precomputed (roped) K/V, as the loop-shared attention uses it.
    with torch.no_grad():
        k = torch.randn(2, attn.n_kv_heads, 16, attn.head_dim)
        v = torch.randn(2, attn.n_kv_heads, 16, attn.head_dim)
    kv = (k.requires_grad_(True), v.requires_grad_(True))
    a = _run(A.reference, attn, x, cos, sin, False, kv=kv)
    kv2 = (k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True))
    b = _run(A.fast, attn, x, cos, sin, False, kv=kv2)
    _cmp(a, b)
    torch.testing.assert_close(kv[0].grad, kv2[0].grad)
    torch.testing.assert_close(kv[1].grad, kv2[1].grad)
