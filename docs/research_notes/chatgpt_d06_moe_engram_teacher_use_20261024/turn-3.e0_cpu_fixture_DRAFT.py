#!/usr/bin/env python3
"""DRAFT ONLY, NOT EXECUTED. E0 CPU gradient contract for Tensor64.

Location: outside repository, no imports until invoked by a future authorized owner.
Scope: synthetic data, fp32 CPU, tiny Engram tables, no teacher/GPU/files.
This script is intentionally NOT a student-quality evaluation.
Sources: experiments/t64_quality/{t64cs_hybrid.py,engram_v2.py,
                                test_moe_top1_router_grad_v1.py,export_engram_v2.py}.
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

DEFAULT_REPO = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
SEEDS = (1996, 1997, 1998)


def fixture(seed, batch=2, seq=16, vocab=64):
    import torch
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq), generator=gen)
    # Different target tokens, no special/pad/teacher semantics; deliberately synthetic.
    y = torch.remainder(x + torch.randint(1, vocab, x.shape, generator=gen), vocab)
    left = torch.randint(0, vocab, (batch, 2), generator=gen)
    return x, y, left


def make_cfg(T64CSConfig, *, use_moe, engram, gate="legacy", route="current"):
    # IMPORTANT: use_engram=False is required even when the new EngramV2 is ON;
    # a non-null engram_v2 creates the new module, replacing legacy HashedEngram.
    flags = {
        "legacy": (False, False),
        "straight_through": (True, True),
        "raw_probability": (True, False),
        "ineffective_st_flag": (False, True),  # explicit negative control
    }
    raw, st = flags[gate]
    return T64CSConfig(
        vocab_size=64, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16,
        max_seq_len=16, n_physical_layers=1, loops=2, n_groups=1,
        shared_ffn_hidden=32, expert_ffn_hidden=32,
        num_experts=4, top_k=1, capacity_factor=16.0, route_mode="per_layer",
        use_moe=use_moe, use_engram=False,
        engram_v2=(
            {"orders": [2, 3], "heads": 2, "d_head": 8,
             "rows": [257, 509], "table_bits": 4, "seed": 0}
            if engram else None
        ),
        moe_route_source=route, moe_prev_passes=3, moe_route_detach=True,
        moe_top1_raw_gate=raw, moe_top1_st_gate=st,
    )


def grad_norm(named_parameters, match):
    import torch
    total = torch.zeros((), dtype=torch.float64)
    for name, parameter in named_parameters:
        if match(name) and parameter.grad is not None:
            total += (parameter.grad.detach().double().square()).sum()
    return math.sqrt(float(total))


def gradients(model, x, y, left, kind, teacher_soft=None):
    import torch
    import torch.nn.functional as F
    model.zero_grad(set_to_none=True)
    logits, aux = model(x, left_ctx=left)
    if kind == "ce":
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.flatten())
    elif kind == "kl":
        assert teacher_soft is not None and teacher_soft.shape == logits.shape
        # Fake normalized student-vocab targets exercise downstream autograd ONLY.
        # They are NOT teacher-scored probabilities and establish no KD correctness.
        loss = F.kl_div(
            F.log_softmax(logits.float().reshape(-1, logits.shape[-1]), dim=-1),
            teacher_soft.reshape(-1, teacher_soft.shape[-1]),
            reduction="batchmean",
        )
    elif kind == "aux":
        assert model.cfg.use_moe
        loss = aux  # only router balance + 0.1*z, no CE nor KD
    else:
        raise ValueError(kind)
    assert torch.isfinite(loss).item(), ("nonfinite_loss", kind)
    loss.backward()
    assert all(torch.isfinite(p.grad).all().item()
               for p in model.parameters() if p.grad is not None), ("nonfinite_grad", kind)
    named = list(model.named_parameters())
    result = {
        "loss": float(loss.detach()), "kind": kind,
        "router_grad": grad_norm(named, lambda n: n.startswith("routers.")),
        "expert_grad": grad_norm(named, lambda n: ".experts." in n),
        "engram_table_grad": grad_norm(named, lambda n: n.startswith("engram.tables.")),
        "engram_key_grad": grad_norm(named, lambda n: n.startswith("engram.k_proj.")),
        "engram_value_grad": grad_norm(named, lambda n: n.startswith("engram.v_proj.")),
        "logits": logits.detach().clone(),
    }
    return result


def route_checks(T64CSHybrid, T64CSConfig, seed):
    import torch
    x, y, left = fixture(seed)
    torch.manual_seed(seed)
    m = T64CSHybrid(make_cfg(T64CSConfig, use_moe=True, engram=False)).cpu().train()
    m.collect_stats = False
    state = copy.deepcopy(m.state_dict())
    arms = {}
    for gate in ("legacy", "straight_through", "raw_probability", "ineffective_st_flag"):
        cfg = make_cfg(T64CSConfig, use_moe=True, engram=False, gate=gate)
        candidate = T64CSHybrid(cfg).cpu().train()
        candidate.load_state_dict(state, strict=True)
        candidate.collect_stats = False
        ce = gradients(candidate, x, y, left, "ce")
        aux = gradients(candidate, x, y, left, "aux")
        arms[gate] = {"ce": ce, "aux": aux}
    # Full forward is required to match between legacy and straight-through,
    # not merely a direct _route() probe.
    assert torch.equal(arms["legacy"]["ce"]["logits"],
                       arms["straight_through"]["ce"]["logits"]), "ST changed forward"
    assert torch.equal(arms["legacy"]["ce"]["logits"],
                       arms["ineffective_st_flag"]["ce"]["logits"]), "ineffective flag changed forward"
    ref = arms["legacy"]["ce"]
    assert ref["router_grad"] < 1e-8, ("unexpected_legacy_router_grad", seed, ref["router_grad"])
    for gate in ("straight_through", "raw_probability"):
        arm = arms[gate]["ce"]
        # Relative floor is a *pilot check*, not a universal healthy-gradient guarantee.
        assert arm["expert_grad"] > 1e-12, ("degenerate_expert_gradient", seed, gate)
        assert arm["router_grad"] > 1e-6 * arm["expert_grad"], (
            "missing_task_gradient", seed, gate, arm["router_grad"], arm["expert_grad"]
        )
    assert arms["ineffective_st_flag"]["ce"]["router_grad"] < 1e-8, (
        "st_without_raw_was_not_ineffective", seed)
    return {gate: {
        kind: {k: v for k, v in receipt.items() if k != "logits"}
        for kind, receipt in result.items()
    } for gate, result in arms.items()}


def hash_parity(EngramV2, exported_hash):
    import torch
    spec = {"orders": [2, 3], "heads": 2, "d_head": 8,
            "rows": [257, 509], "table_bits": 4, "seed": 0}
    from experiments.t64_quality.engram_v2 import engram_v2_indices
    ids = torch.tensor([[2, 19, 4, 5, 63]], dtype=torch.long)
    left = torch.tensor([[7, 11]], dtype=torch.long)
    idx = engram_v2_indices(ids, [2, 3], 2, [257, 509], 64, left, 0)
    full = left[0].tolist() + ids[0].tolist()
    for oi, order in enumerate((2, 3)):
        rows = (257, 509)[oi]
        for head in range(2):
            for pos in range(ids.shape[1]):
                end = 2 + pos + 1
                gram = full[end - order:end]
                expected = exported_hash(order, head, gram, num_rows=rows, seed=0)
                assert int(idx[oi][head][0, pos]) == expected, (
                    "hash_mismatch", order, head, pos)
    return {"positions": int(ids.shape[1]), "heads": 2, "orders": [2, 3]}


def engram_checks(T64CSHybrid, T64CSConfig, seed):
    import torch
    x, y, left = fixture(seed)
    torch.manual_seed(seed)
    cfg = make_cfg(T64CSConfig, use_moe=False, engram=True)
    m = T64CSHybrid(cfg).cpu().train()
    m.collect_stats = False
    m.engram.collect_stats = False
    assert m.engram.__class__.__name__ == "EngramV2", "not_new_engram"
    assert torch.count_nonzero(m.engram.v_proj.weight).item() == 0, "v_proj_not_zero_init"

    # Fresh same-weights muted control: both have identical number of model parameters.
    # Not a matched-training baseline, only a forward parity assertion at cold start.
    muted = copy.deepcopy(m)
    muted.engram_muted = True
    muted.collect_stats = False
    out0 = m(x, left_ctx=left)[0].detach()
    out_muted = muted(x, left_ctx=left)[0].detach()
    assert torch.equal(out0, out_muted), "cold_start_identity_broken"

    optimizer = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    receipts = []
    for step in range(6):
        ce = gradients(m, x, y, left, "ce")
        receipts.append({"step": step, **{k: v for k, v in ce.items() if k != "logits"}})
        if step == 0:
            assert ce["engram_table_grad"] < 1e-12
            assert ce["engram_key_grad"] < 1e-12
            assert ce["engram_value_grad"] > 1e-12, "value_proj_no_gradient"
        if step in (1, 5):
            assert ce["engram_table_grad"] > 1e-12, (
                "table_gradient_still_zero", seed, step, ce["engram_table_grad"])
            assert ce["engram_key_grad"] > 1e-12, (
                "key_gradient_still_zero", seed, step, ce["engram_key_grad"])
        if step < 5:
            optimizer.step()  # applies gradients just computed
    # Additional QAT-on smokes without optimizer update; preserve independent receipt.
    m.enable_qat(True)
    qat = gradients(m, x, y, left, "ce")
    return {
        "cold_start_and_unmuted": receipts,
        "qat_smoke": {k: v for k, v in qat.items() if k != "logits"},
    }


def combined_checks(T64CSHybrid, T64CSConfig, seed):
    import torch
    x, y, left = fixture(seed)
    torch.manual_seed(seed)
    cfg = make_cfg(T64CSConfig, use_moe=True, engram=True, gate="straight_through")
    model = T64CSHybrid(cfg).cpu().train()
    model.collect_stats = False
    model.engram.collect_stats = False
    # Break expected Engram identity deliberately, via one CE warmup optimizer step.
    # This tests a warmed model, not a production checkpoint.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    _ = gradients(model, x, y, left, "ce")
    optimizer.step()
    model.zero_grad(set_to_none=True)

    g = torch.Generator(device="cpu").manual_seed(seed + 100000)
    fake_logits = torch.randn((x.shape[0], x.shape[1], cfg.vocab_size), generator=g)
    fake_targets = fake_logits.softmax(-1)
    assert torch.allclose(fake_targets.sum(-1), torch.ones_like(fake_targets[..., 0]))
    ce = gradients(model, x, y, left, "ce")
    kl = gradients(model, x, y, left, "kl", teacher_soft=fake_targets)
    assert ce["router_grad"] > 0 and kl["router_grad"] > 0, "router_loss_path_missing"
    assert ce["engram_table_grad"] > 0 and kl["engram_table_grad"] > 0, "engram_loss_path_missing"
    return {
        "fake_soft_targets_only": True,
        "ce": {k: v for k, v in ce.items() if k != "logits"},
        "kl": {k: v for k, v in kl.items() if k != "logits"},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--output", type=Path, required=True,
                    help="Explicitly authorized task-local output, never a repo path")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    output = args.output.resolve()
    assert repo.exists() and output != repo and repo not in output.parents, "do_not_write_to_repo"
    assert output.parent.exists(), "caller_precreates_task_dir"
    sys.path.insert(0, str(repo))
    import torch
    from experiments.t64_quality.t64cs_hybrid import T64CSHybrid, T64CSConfig
    from experiments.t64_quality.export_engram_v2 import engram_v2_hash
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    receipts = {
        "schema": "t64-e0-cpu-mechanism-draft-v1",
        "draft_implementation": True,
        "not_a_teacher_or_quality_measurement": True,
        "cpu_torch": str(torch.__version__),
        "repo": str(repo),
        "hash_parity": hash_parity(None, engram_v2_hash),
        "seeds": {},
    }
    for seed in SEEDS:
        receipts["seeds"][str(seed)] = {
            "moe_top1": route_checks(T64CSHybrid, T64CSConfig, seed),
            "engram_v2": engram_checks(T64CSHybrid, T64CSConfig, seed),
            "combined": combined_checks(T64CSHybrid, T64CSConfig, seed),
        }
    # If executed by an approved operator, only an explicitly specified task-local
    # receipt is written, atomically, and no model/corpus/teacher files are touched.
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_text(json.dumps(receipts, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(output)
    print(f"PASS {len(SEEDS)} seeds; receipt: {output}")


if __name__ == "__main__":
    main()
