"""CPU regressions for opt-in S2 host-sync removal (--s2-no-sync)."""
import torch
import torch.nn.functional as F

from experiments.t64_quality import kernel_optimizations as kopt
from experiments.t64_quality import moe_lookahead as mla
from experiments.t64_quality.t64cs_hybrid import StreamedExpertPool, T64CSConfig, T64CSHybrid
from experiments.t64_quality.test_t64cs_hybrid import TINY


def make_model(s2_no_sync=False):
    torch.manual_seed(801)
    model = T64CSHybrid(T64CSConfig(**dict(
        TINY, use_moe=True, use_engram=False, moe_telemetry=True,
    )))
    model.s2_no_sync = s2_no_sync
    if s2_no_sync:
        model.moe_telemetry_log_only = True
    return model


def forward_loss(model, ids, targets):
    logits, aux = model(ids)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) + 0.01 * aux


def test_flag_off_keeps_logged_loss_and_stats_unchanged():
    default = make_model()
    explicit_off = make_model(s2_no_sync=False)
    ids = torch.randint(0, 256, (2, 7))
    targets = torch.randint(0, 256, (2, 7))
    loss_default = forward_loss(default, ids, targets)
    loss_off = forward_loss(explicit_off, ids, targets)
    assert torch.equal(loss_default, loss_off)
    assert default.moe_telemetry == explicit_off.moe_telemetry
    assert default.last_stats == explicit_off.last_stats


def test_s2_no_sync_preserves_three_microbatch_update_exactly():
    baseline = make_model(s2_no_sync=False)
    s2_model = make_model(s2_no_sync=True)
    opt0 = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    opt1 = torch.optim.AdamW(s2_model.parameters(), lr=1e-3)
    batches = [(torch.randint(0, 256, (2, 6)), torch.randint(0, 256, (2, 6))) for _ in range(3)]

    for micro, (ids, targets) in enumerate(batches):
        s2_model.collect_stats = (micro == 2)
        opt0.zero_grad(set_to_none=True) if micro == 0 else None
        opt1.zero_grad(set_to_none=True) if micro == 0 else None
        loss0 = forward_loss(baseline, ids, targets) / 3
        loss1 = forward_loss(s2_model, ids, targets) / 3
        assert torch.equal(loss0, loss1)
        loss0.backward()
        loss1.backward()

    for (name0, p0), (name1, p1) in zip(baseline.named_parameters(), s2_model.named_parameters()):
        assert name0 == name1
        assert torch.equal(p0.grad, p1.grad), name0
    opt0.step()
    opt1.step()
    for (name0, p0), (name1, p1) in zip(baseline.named_parameters(), s2_model.named_parameters()):
        assert name0 == name1
        assert torch.equal(p0, p1), name0


def test_logging_microbatch_stats_and_telemetry_match_flag_off():
    baseline = make_model(s2_no_sync=False)
    s2_model = make_model(s2_no_sync=True)
    ids = torch.randint(0, 256, (2, 7))
    with torch.no_grad():
        baseline(ids)
        s2_model.collect_stats = True
        s2_model(ids)
    assert baseline.moe_telemetry == s2_model.moe_telemetry
    assert baseline.last_stats == s2_model.last_stats
    assert baseline.stats_for_log() == s2_model.stats_for_log()


def test_nonlogging_microbatch_skips_stat_computations(monkeypatch):
    model = make_model(s2_no_sync=True)
    model.collect_stats = False

    orig_pool_fwd = StreamedExpertPool.forward

    def intercepted_pool_fwd(self_pool, x, idx, weights, capacity, qat=False, collect_stats=True):
        assert collect_stats is False
        y, dropped = orig_pool_fwd(self_pool, x, idx, weights, capacity, qat=qat, collect_stats=collect_stats)
        assert dropped is None
        return y, dropped

    monkeypatch.setattr(StreamedExpertPool, "forward", intercepted_pool_fwd)

    def fail(*args, **kwargs):
        raise AssertionError("route_telemetry ran on a non-logging micro-batch")

    monkeypatch.setattr(mla, "route_telemetry", fail)

    model(torch.randint(0, 256, (2, 7)))

    monkeypatch.setattr(model, "expert_cosine_mean", fail)
    model.stats_for_log()


def test_kopt_apply_optimizations_enables_s2_no_sync():
    cfg = T64CSConfig(**dict(TINY, use_moe=True))
    model = T64CSHybrid(cfg)
    assert model.s2_no_sync is False
    assert model.moe_telemetry_log_only is False

    kopt.apply_optimizations(model, cfg, ["s2_no_sync"], device=torch.device("cpu"))
    assert model.s2_no_sync is True
    assert model.moe_telemetry_log_only is True
