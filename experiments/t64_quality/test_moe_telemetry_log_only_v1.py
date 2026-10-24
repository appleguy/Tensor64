"""CPU regressions for opt-in logging-only MoE route telemetry."""
import torch
import torch.nn.functional as F

from experiments.t64_quality import moe_lookahead as mla
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.test_t64cs_hybrid import TINY


def make_model(log_only=False):
    torch.manual_seed(801)
    model = T64CSHybrid(T64CSConfig(**dict(
        TINY, use_moe=True, use_engram=False, moe_telemetry=True,
    )))
    model.moe_telemetry_log_only = log_only
    return model


def forward_loss(model, ids, targets):
    logits, aux = model(ids)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) + 0.01 * aux


def test_flag_off_keeps_logged_loss_and_telemetry_unchanged():
    default = make_model()
    explicit_off = make_model(log_only=False)
    ids = torch.randint(0, 256, (2, 7))
    targets = torch.randint(0, 256, (2, 7))
    loss_default = forward_loss(default, ids, targets)
    loss_off = forward_loss(explicit_off, ids, targets)
    assert torch.equal(loss_default, loss_off)
    assert default.moe_telemetry == explicit_off.moe_telemetry
    assert default.last_stats == explicit_off.last_stats


def test_logging_only_preserves_three_microbatch_update_exactly():
    baseline = make_model(log_only=False)
    log_only = make_model(log_only=True)
    opt0 = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    opt1 = torch.optim.AdamW(log_only.parameters(), lr=1e-3)
    batches = [(torch.randint(0, 256, (2, 6)), torch.randint(0, 256, (2, 6))) for _ in range(3)]

    for micro, (ids, targets) in enumerate(batches):
        log_only.collect_stats = micro == 2
        opt0.zero_grad(set_to_none=True) if micro == 0 else None
        opt1.zero_grad(set_to_none=True) if micro == 0 else None
        loss0 = forward_loss(baseline, ids, targets) / 3
        loss1 = forward_loss(log_only, ids, targets) / 3
        assert torch.equal(loss0, loss1)
        loss0.backward()
        loss1.backward()

    for (name0, p0), (name1, p1) in zip(baseline.named_parameters(), log_only.named_parameters()):
        assert name0 == name1
        assert torch.equal(p0.grad, p1.grad), name0
    opt0.step()
    opt1.step()
    for (name0, p0), (name1, p1) in zip(baseline.named_parameters(), log_only.named_parameters()):
        assert name0 == name1
        assert torch.equal(p0, p1), name0


def test_logging_microbatch_route_telemetry_matches_flag_off():
    baseline = make_model(log_only=False)
    log_only = make_model(log_only=True)
    ids = torch.randint(0, 256, (2, 7))
    with torch.no_grad():
        baseline(ids)
        log_only.collect_stats = True
        log_only(ids)
    assert baseline.moe_telemetry == log_only.moe_telemetry


def test_nonlogging_microbatch_skips_route_telemetry(monkeypatch):
    model = make_model(log_only=True)
    model.collect_stats = False

    def fail(*args, **kwargs):
        raise AssertionError("route_telemetry ran on a non-logging micro-batch")

    monkeypatch.setattr(mla, "route_telemetry", fail)
    model(torch.randint(0, 256, (2, 7)))

    monkeypatch.setattr(model, "expert_cosine_mean", fail)
    model.stats_for_log()
