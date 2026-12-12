from __future__ import annotations

import torch

from experiments.t64_quality.engram_v2 import engram_v2_indices
from trainer_core.kernels import engram as E
from trainer_core.model import build_model
from trainer_core.tests._tiny import TINY_ARCH


def _engram(seed=0):
    torch.manual_seed(seed)
    model = build_model(TINY_ARCH, vocab=128)
    return model


def _dense_grads(tables):
    return [t.grad.to_dense().clone() if t.grad is not None else None for t in tables]


def test_lookup_parity_output_and_sparse_grads():
    model = _engram()
    eng = model.engram
    ids = torch.randint(0, 128, (3, 16))
    x = torch.randn(3, 16, 64)
    g = torch.randn(3, 16, 64)

    eng.lookup = E.reference
    for t in eng.tables:
        t.grad = None
    y_ref, _ = eng(x, ids)
    (y_ref * g).sum().backward()
    g_ref = _dense_grads(eng.tables)

    eng.lookup = E.stacked
    E.cache_bump()
    for t in eng.tables:
        t.grad = None
    y_fast, _ = eng(x, ids)
    (y_fast * g).sum().backward()
    g_fast = _dense_grads(eng.tables)

    torch.testing.assert_close(y_ref, y_fast, rtol=1e-6, atol=1e-6)
    for a, b in zip(g_ref, g_fast):
        assert a is not None and b is not None
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    assert sum(int(t.grad._nnz()) for t in eng.tables) > 0


def test_cache_bump_after_table_update():
    eng = _engram().engram
    ids = torch.randint(0, 128, (2, 8))
    idx = engram_v2_indices(ids, eng.orders, eng.heads, eng.rows, eng.sentinel,
                            None, eng.seed, doc_bos=None)
    with torch.no_grad():
        a = E.stacked(eng.tables, idx, torch.device("cpu"))
        eng.tables[0].add_(1.0)
        b = E.stacked(eng.tables, idx, torch.device("cpu"))  # stale cache
        E.cache_bump()
        c = E.stacked(eng.tables, idx, torch.device("cpu"))  # rebuilt cache
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_compiled_engram_preserves_sparse_table_gradients():
    eng = _engram().engram
    ids = torch.randint(0, 128, (2, 8))
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        eng.v_proj.weight.normal_(std=0.02)

    eager, _ = eng(x, ids, qat=True)
    eager.square().sum().backward()
    expected = _dense_grads(eng.tables)
    eng.zero_grad(set_to_none=True)

    compiled = torch.compile(eng, backend="aot_eager")
    actual, _ = compiled(x, ids, qat=True)
    actual.square().sum().backward()
    torch.testing.assert_close(actual, eager)
    for table, gradient in zip(eng.tables, expected, strict=True):
        assert table.grad.is_sparse
        assert torch.count_nonzero(gradient)
        torch.testing.assert_close(table.grad.to_dense(), gradient)
