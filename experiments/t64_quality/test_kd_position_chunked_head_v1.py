"""CPU exactness check for position-chunked KD heads and accumulated gradients."""
from __future__ import annotations

import copy
import json

import torch
import torch.nn.functional as F

from experiments.t64_quality.kd_chunked_head_v1 import kd_position_chunked_head_loss
from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def _fixture(seed: int):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 128, (2, 4), generator=generator)
    y = torch.randint(0, 128, (2, 4), generator=generator)
    y[0, 1] = -100
    y[1, 3] = -100
    topi = torch.stack([torch.randperm(128, generator=generator)[:5] for _ in range(8)]).view(2, 4, 5)
    q = torch.rand((2, 4, 5), generator=generator)
    q = torch.softmax(q, dim=-1) * 0.8
    tail = 1.0 - q.sum(dim=-1)
    valid = torch.tensor([[True, True, False, True], [False, True, True, True]])
    return x, y, topi, q, tail, valid


def _diff(reference: torch.Tensor, candidate: torch.Tensor):
    delta = (reference - candidate).abs()
    relative = delta / reference.abs().clamp_min(torch.finfo(reference.dtype).tiny)
    return float(delta.max().detach()), float(relative.max().detach()), torch.equal(reference, candidate)


def _compare_grads(reference: T64CSHybrid, candidate: T64CSHybrid):
    max_abs = 0.0
    max_rel = 0.0
    different = []
    for (name_a, param_a), (name_b, param_b) in zip(reference.named_parameters(), candidate.named_parameters()):
        assert name_a == name_b
        if param_a.grad is None or param_b.grad is None:
            if param_a.grad is not param_b.grad:
                different.append(name_a + " (None mismatch)")
            continue
        abs_diff, rel_diff, equal = _diff(param_a.grad, param_b.grad)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        if not equal:
            different.append(name_a)
    return {"max_abs": max_abs, "max_rel": max_rel, "exact": not different,
            "different_parameters": different}


def _one_loss(model: T64CSHybrid, x, y, topi, q, tail, valid, lam: float, chunked: bool):
    if chunked:
        hidden, aux, head_weights = model(x, return_head_features=True)
        mixed, nll, kd, coverage = kd_position_chunked_head_loss(
            hidden, y, topi, q, tail, valid, lam, head_weights, chunk_tokens=3)
    else:
        logits, aux = model(x)
        mixed, kd, coverage = kd_mixed_loss(logits, y, topi, q, tail, valid, lam)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        if lam == 0.0:
            mixed = nll
    return mixed, nll, kd, coverage, aux


def _run_case(head: str, qat: bool, lam: float):
    cfg = T64CSConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
        max_seq_len=16, n_physical_layers=1, loops=2, shared_ffn_hidden=64,
        use_moe=False, use_engram=False, head_rank=(64 if head == "factorized" else None),
    )
    torch.manual_seed(271828)
    baseline = T64CSHybrid(cfg).cpu().train()
    chunked = copy.deepcopy(baseline)
    baseline.enable_qat(qat)
    chunked.enable_qat(qat)
    x, y, topi, q, tail, valid = _fixture(1001)
    base_loss, base_nll, base_kd, base_cov, base_aux = _one_loss(
        baseline, x, y, topi, q, tail, valid, lam, False)
    chunk_loss, chunk_nll, chunk_kd, chunk_cov, chunk_aux = _one_loss(
        chunked, x, y, topi, q, tail, valid, lam, True)
    base_total = base_loss + 0.01 * base_aux
    chunk_total = chunk_loss + 0.01 * chunk_aux
    loss_diff = _diff(base_loss, chunk_loss)
    total_diff = _diff(base_total, chunk_total)
    nll_diff = _diff(base_nll, chunk_nll)
    kd_diff = _diff(base_kd, chunk_kd)
    cov_diff = _diff(base_cov, chunk_cov)
    base_total.backward()
    chunk_total.backward()
    single_grads = _compare_grads(baseline, chunked)

    baseline.zero_grad(set_to_none=True)
    chunked.zero_grad(set_to_none=True)
    accum_base = torch.zeros((), dtype=torch.float32)
    accum_chunk = torch.zeros((), dtype=torch.float32)
    for seed in (2003, 2004):
        x, y, topi, q, tail, valid = _fixture(seed)
        base_loss, _, _, _, base_aux = _one_loss(baseline, x, y, topi, q, tail, valid, lam, False)
        chunk_loss, _, _, _, chunk_aux = _one_loss(chunked, x, y, topi, q, tail, valid, lam, True)
        base_micro = (base_loss + 0.01 * base_aux) / 2
        chunk_micro = (chunk_loss + 0.01 * chunk_aux) / 2
        accum_base = accum_base + base_micro.detach()
        accum_chunk = accum_chunk + chunk_micro.detach()
        base_micro.backward()
        chunk_micro.backward()
    accum_loss_diff = _diff(accum_base, accum_chunk)
    accum_grads = _compare_grads(baseline, chunked)

    return {
        "head": head,
        "qat": qat,
        "lambda": lam,
        "single_microbatch": {
            "loss_max_abs": loss_diff[0], "loss_max_rel": loss_diff[1], "loss_exact": loss_diff[2],
            "loss_with_aux_max_abs": total_diff[0], "loss_with_aux_max_rel": total_diff[1],
            "loss_with_aux_exact": total_diff[2],
            "ce_metric_max_abs": nll_diff[0], "ce_metric_max_rel": nll_diff[1], "ce_metric_exact": nll_diff[2],
            "kd_metric_max_abs": kd_diff[0], "kd_metric_max_rel": kd_diff[1], "kd_metric_exact": kd_diff[2],
            "coverage_exact": cov_diff[2],
            "gradients": single_grads,
        },
        "two_microbatch_accumulation": {
            "loss_max_abs": accum_loss_diff[0], "loss_max_rel": accum_loss_diff[1],
            "loss_exact": accum_loss_diff[2], "gradients": accum_grads,
        },
    }


def main():
    torch.set_num_threads(4)
    reports = [_run_case(head, qat, lam)
               for head in ("tied", "factorized") for qat in (False, True) for lam in (0.0, 0.37)]
    print(json.dumps({"torch": torch.__version__, "threads": torch.get_num_threads(), "cases": reports}, sort_keys=True))
    failures = []
    for case in reports:
        for label in ("single_microbatch", "two_microbatch_accumulation"):
            result = case[label]
            if not result["loss_exact"] or not result["gradients"]["exact"]:
                failures.append(f"{case['head']} qat={case['qat']} {label}")
        if not case["single_microbatch"]["loss_with_aux_exact"]:
            failures.append(f"{case['head']} qat={case['qat']} single total loss")
    if failures:
        raise SystemExit("exactness failure: " + "; ".join(failures))


if __name__ == "__main__":
    main()
