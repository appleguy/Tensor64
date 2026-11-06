"""Continuation must bind execution choices that can change model arithmetic."""
from types import SimpleNamespace

from experiments.t64_quality.train_t64cs import g2b_fixture_update_contract


def test_execution_choices_are_bound_on_resume():
    keys = ("steps batch_size seq_len grad_accum seed lr min_lr_frac lr_schedule "
            "wsd_cooldown_frac warmup weight_decay engram_lr_mult aux_coef optimizer "
            "muon_lr_mult qat_bits qat_scale compile compile_mode compile_fullgraph "
            "compile_dynamic moe_dispatch jit_eltwise").split()
    args = SimpleNamespace(**{key: None for key in keys}, g2b_cpu_fixture_dev_catalog_sha=None)
    args.moe_dispatch = "legacy"
    baseline = g2b_fixture_update_contract(args, {"d_model": 16}, [])
    assert baseline["version"] == 2
    args.moe_dispatch = "static"
    assert g2b_fixture_update_contract(args, {"d_model": 16}, []) != baseline
    args.moe_dispatch = "legacy"
    args.jit_eltwise = "rms,rope,swiglu"
    assert g2b_fixture_update_contract(args, {"d_model": 16}, []) != baseline
