"""CPU tests for the opt-in MoR training-step options (--defer-stats, --jit-eltwise, --torch-profile-dir)."""
import torch

from experiments.t64_quality import eltwise_jit
from experiments.t64_quality import model as M
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def _tiny():
    cfg = T64CSConfig(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=32, n_physical_layers=1,
                      loops=2, shared_ffn_hidden=64, use_moe=False, use_engram=False, core_resident=True, kv_share_loops=True,
                      engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 263], "table_bits": 4, "seed": 0})
    torch.manual_seed(0)
    return T64CSHybrid(cfg)


def test_defer_stats_keeps_logits_and_skips_gate_stat():
    m = _tiny().train()
    x = torch.randint(0, 256, (2, 16))
    left = torch.randint(0, 256, (2, 2))
    on, _ = m(x, left_ctx=left)
    assert "engram_gate_mean" in m.last_stats
    m.last_stats = {}
    m.collect_stats = False
    m.engram.collect_stats = False
    off, _ = m(x, left_ctx=left)
    assert torch.equal(on, off)
    assert "engram_gate_mean" not in m.last_stats


def _three_step_device_telemetry(enabled):
    torch.manual_seed(441)
    m = _tiny().train()
    m.device_telemetry = enabled
    m.engram.device_telemetry = enabled
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    batches = [(torch.randint(0, 256, (2, 8)), torch.randint(0, 256, (2, 8)),
                torch.randint(0, 256, (2, 2))) for _ in range(3)]
    observed = []
    for x, y, left in batches:
        opt.zero_grad(set_to_none=True)
        logits, aux = m(x, left_ctx=left)
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1)) + aux
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        stats = m.stats_for_log()
        observed.append((loss.detach().item().hex(), float(grad_norm).hex(),
                         {k: round(v, 4) for k, v in stats.items()}))
    return observed


def test_device_telemetry_three_step_eager_is_bitwise_equal():
    assert _three_step_device_telemetry(False) == _three_step_device_telemetry(True)


def test_jit_rmsnorm_matches_eager_forward_and_grad():
    n = M.RMSNorm(64)
    x = torch.randn(4, 8, 64, requires_grad=True)
    ref = n(x)
    ref.square().sum().backward()
    g_ref = x.grad.clone()
    x.grad = None
    orig = M.RMSNorm.forward
    try:
        eltwise_jit.enable("rms")
        got = n(x)
        got.square().sum().backward()
    finally:
        M.RMSNorm.forward = orig
    assert torch.allclose(ref, got, atol=1e-6)
    assert torch.allclose(g_ref, x.grad, atol=1e-4)
