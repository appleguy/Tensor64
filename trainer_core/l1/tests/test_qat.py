"""STE quantizer parity with the exporter (torch, run where torch exists)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trainer_core.l1 import quant
from trainer_core.l1.qat import QAT, fake_act, fake_kv, fake_q, fake_w4, fake_w8


def as_numpy(tensor):
    return tensor.detach().cpu().numpy().astype(np.float32)


def test_fake_w4_matches_exporter_dequant():
    rng = np.random.default_rng(21)
    weight = (rng.standard_normal((512, 512)) * 0.02).astype(np.float32)
    reference = quant.quantize_w4(weight, allowed=(0, 1, 2, 3)).dequant()
    got = as_numpy(fake_w4(torch.from_numpy(weight), allowed=(0, 1, 2, 3)))
    assert np.array_equal(got.view(np.uint32), reference.view(np.uint32))


def test_fake_w4_tail_columns():
    rng = np.random.default_rng(22)
    weight = (rng.standard_normal((64, 72)) * 0.02).astype(np.float32)
    reference = quant.quantize_w4(weight, allowed=(0, 1, 2, 3)).dequant()
    got = as_numpy(fake_w4(torch.from_numpy(weight), allowed=(0, 1, 2, 3)))
    assert np.array_equal(got.view(np.uint32), reference.view(np.uint32))


def test_fake_act_matches_quantize_act():
    rng = np.random.default_rng(23)
    x = (rng.standard_normal((4, 128)) * 0.7).astype(np.float32)
    got = as_numpy(fake_act(torch.from_numpy(x)))
    want = np.stack([quant.quantize_act(row)[0].astype(np.float32) * quant.quantize_act(row)[1]
                     for row in x])
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_fake_q_and_kv_match_exporters():
    rng = np.random.default_rng(24)
    x = (rng.standard_normal((3, 4, 64)) * 0.5).astype(np.float32)
    got_q = as_numpy(fake_q(torch.from_numpy(x)))
    got_kv = as_numpy(fake_kv(torch.from_numpy(x)))
    want_q = np.empty_like(x)
    want_kv = np.empty_like(x)
    for index in np.ndindex(x.shape[:-1]):
        c, s = quant.quantize_q(x[index])
        want_q[index] = c.astype(np.float32) * s
        c, s = quant.quantize_kv(x[index])
        want_kv[index] = c.astype(np.float32) * s
    assert np.array_equal(got_q.view(np.uint32), want_q.view(np.uint32))
    assert np.array_equal(got_kv.view(np.uint32), want_kv.view(np.uint32))


def test_fake_w8_matches_router():
    rng = np.random.default_rng(25)
    weight = (rng.standard_normal((29, 512)) * 0.05).astype(np.float32)
    reference = quant.quantize_w8(weight).dequant()
    got = as_numpy(fake_w8(torch.from_numpy(weight)))
    assert np.array_equal(got.view(np.uint32), reference.view(np.uint32))


def test_ste_passes_gradient():
    weight = torch.nn.Parameter(torch.randn(64, 128) * 0.02)
    x = torch.randn(4, 128)
    out = torch.nn.functional.linear(x, fake_w4(weight))
    out.square().mean().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert weight.grad.abs().sum() > 0


def test_qat_modes():
    assert QAT.mode("none") is None
    w4 = QAT.mode("w4")
    assert w4 is not None and w4.weights and not w4.act and w4.head and w4.adapter
    full = QAT.mode("full")
    assert full is not None and full.weights and full.act and full.router and full.kv and full.engram


def test_q_and_linear_are_distinct_at_binary32_ties():
    x = np.array([983094710, 984430202, 1067647232], np.uint32).view(np.float32)
    ac, sa = quant.quantize_act(x)
    qc, sq = quant.quantize_q(x)
    assert sa == sq and (ac != qc).any()
    assert np.array_equal(as_numpy(fake_act(torch.tensor(x))), ac.astype(np.float32)*sa)
    assert np.array_equal(as_numpy(fake_q(torch.tensor(x))), qc.astype(np.float32)*sq)


def test_q_and_k_tiles_follow_the_exported_half_split_layout():
    from trainer_core.l1.qat import fake_rotary_w4
    weight = np.random.default_rng(132).normal(size=(128, 72)).astype(np.float32)*.05
    weight[10] *= 31.
    w = torch.nn.Parameter(torch.tensor(weight))
    packed = quant.quantize_w4(quant.permute_interleaved_to_half_split(weight, 64)).dequant()
    got = fake_rotary_w4(w)
    assert np.array_equal(quant.permute_interleaved_to_half_split(as_numpy(got), 64), packed)
    assert not np.array_equal(as_numpy(got), as_numpy(fake_w4(w)))
    got.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def test_stack_rounds_per_plane_with_tail_and_fails_closed():
    from trainer_core.l1.qat import fake_w4_stack
    stack = torch.zeros(3, 32, 72)
    stack[:, 7, 13] = torch.tensor([0., .03125, 8.])
    stack[:, -1, -1] = .03113
    packed = np.stack([quant.quantize_w4(m.numpy(), allowed=(0, 1)).dequant() for m in stack])
    assert np.array_equal(as_numpy(fake_w4_stack(stack)), packed)
    with pytest.raises(ValueError):
        fake_w4_stack(stack, allowed=(0,))
    with pytest.raises(ValueError):
        fake_w4_stack(stack * 4.)


def test_full_path_keeps_parameter_flags_and_model_local_cache():
    q = QAT.mode("full")
    m = torch.nn.Linear(64, 64, bias=False)
    z = torch.randn(16, 64)
    local = q.forward_scope()
    assert local.weight(m.weight) is local.weight(m.weight)
    assert len(q._cache) == 0 and q.forward_scope()._cache == {}
    k = local.encode_kv(z * 1.e-5)
    assert (k * 2**14 == torch.round(k * 2**14)).all()
    for out in (local.project_adapter(m, m, z), local.route(m, z),
                local.encode_q(z), local.readout(m.weight, z)):
        assert out.shape == z.shape and torch.isfinite(out).all()
    ids = torch.tensor([1, 2, 2, 7])
    local.engram_rows(m.weight, ids).sum().backward()
    grad = m.weight.grad.coalesce()
    assert grad.is_sparse and grad.indices().tolist() == [[1, 2, 7]]
    assert grad.values()[:, 0].tolist() == [1., 2., 1.]


def test_w8_routes_keep_floating_activations():
    rng = np.random.default_rng(109)
    router = quant.quantize_w8(rng.normal(size=(29, 512)).astype(np.float32) * .022)
    x = rng.normal(size=(4, 512)).astype(np.float32)
    scores = quant.w8_scores(router, x)
    assert scores.shape == (4, 29)
    for i in range(len(x)):
        assert np.array_equal(scores[i], quant.w8_scores(router, x[i]))
        assert np.array_equal(scores[i], quant.seq_sum(router.dequant() * x[i]))
