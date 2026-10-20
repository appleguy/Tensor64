import pytest
import torch

from experiments.t64_quality.t64cs_hybrid import StreamedExpertPool, _expert_positions


@pytest.mark.parametrize("n,e,k,capacity,qat", [
    (7, 8, 1, 7, False), (19, 8, 2, 19, True),
    (4096, 8, 2, 1, False), (4096, 32, 2, 1, True),
])
def test_static_matches_legacy_outputs_and_gradients(n, e, k, capacity, qat):
    torch.manual_seed(1307 + n + e + k + capacity + int(qat))
    legacy = StreamedExpertPool(64, 64, e)
    static = StreamedExpertPool(64, 64, e)
    torch.nn.init.normal_(legacy.w_gate_up, std=0.02)
    torch.nn.init.normal_(legacy.w_down, std=0.02)
    static.load_state_dict(legacy.state_dict())
    static.dispatch_mode = "static"
    idx = torch.randint(e, (n, k))
    weights = torch.rand(n, k)
    x0 = torch.randn(n, 64, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    y0, d0 = legacy(x0, idx, weights, capacity, qat)
    y1, d1 = static(x1, idx, weights, capacity, qat)
    assert torch.equal(y0, y1)
    assert torch.equal(d0, d1)
    y0.square().sum().backward()
    y1.square().sum().backward()
    assert torch.equal(x0.grad, x1.grad)
    for name in ("w_gate_up", "w_down"):
        p0 = dict(legacy.named_parameters())[name]
        p1 = dict(static.named_parameters())[name]
        assert torch.equal(p0.grad, p1.grad), name


def test_static_positions_match_legacy_flattened_order():
    for experts in (8, 32):
        idx = torch.randint(experts, (1000,))
        expected = (torch.nn.functional.one_hot(idx, experts).cumsum(0) - 1).gather(1, idx[:, None]).squeeze(1)
        assert torch.equal(_expert_positions(idx, experts, static=True), expected)


def test_static_dispatch_compiles_fullgraph_without_breaks():
    torch.manual_seed(4)
    for experts in (8, 32):
        pool = StreamedExpertPool(4, 3, experts)
        torch.nn.init.normal_(pool.w_gate_up, std=0.02)
        torch.nn.init.normal_(pool.w_down, std=0.02)
        pool.dispatch_mode = "static"
        args = (torch.randn(16, 4), torch.randint(experts, (16, 2)), torch.rand(16, 2), 4, False)
        compiled = torch.compile(pool, backend="aot_eager", fullgraph=True)
        assert torch.equal(compiled(*args)[0], pool(*args)[0])
        static_explain = torch._dynamo.explain(pool)(*args)
        assert static_explain.graph_break_count == 0

    legacy = StreamedExpertPool(4, 3, 8)
    legacy_args = (torch.randn(16, 4), torch.randint(8, (16, 2)), torch.rand(16, 2), 4, False)
    legacy_explain = torch._dynamo.explain(legacy)(*legacy_args)
    assert legacy_explain.graph_break_count > 0
