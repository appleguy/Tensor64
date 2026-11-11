"""Regression coverage for the tensor-to-host syncs in the compiled trainer forward."""

import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def test_compiled_training_forward_has_no_graph_breaks():
    cfg = T64CSConfig(
        vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32,
        max_seq_len=16, shared_ffn_hidden=64, num_experts=4,
        expert_ffn_hidden=64, engram_slots=1021, engram_dim=32,
        n_physical_layers=2, loops=2, use_moe=True, moe_telemetry=True,
    )
    model = T64CSHybrid(cfg).train()
    for block in model.blocks:
        block.experts.dispatch_mode = "static"
    model.moe_telemetry_log_only = True
    model.s2_no_sync = True
    model.collect_stats = True
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))

    explanation = torch._dynamo.explain(model)(tokens)

    assert explanation.graph_break_count == 0, explanation.break_reasons
