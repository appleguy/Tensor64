#!/usr/bin/env python3
"""Non-disruptive D640 alternative: preserve RNG micro-draws while fusing GPU work.

The live train_t64cs_d640.py is left untouched. --perf-coalesce=2 replaces each
pair of original sampler draws (B=16) with a single B=32 forward/backward and
halves the gradient accumulation count, preserving the number and exact order
of tokens per optimizer update. Checkpoint/model/optimizer formats are unchanged.

MoE batch-level balance/capacity statistics are not mathematically additive;
test numerical drift and only A/B live hardware at a lead-approved checkpoint.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality import train_t64cs_d640 as baseline


def coalesced_draw(draw, batch_size: int, factor: int):
    if factor < 1 or batch_size < 1 or batch_size % factor:
        raise ValueError("coalesce factor must divide the effective batch size")
    if factor == 1:
        return draw(batch_size)
    chunks = [draw(batch_size // factor) for _ in range(factor)]
    return tuple(
        (torch.cat([chunk[i] for chunk in chunks], dim=0)
         if chunks[0][i] is not None else None)
        for i in range(len(chunks[0]))
    )


def _option_value(args, flag: str) -> tuple[int, int]:
    indices = [i for i, x in enumerate(args) if x == flag or x.startswith(flag + "=")]
    if len(indices) != 1:
        raise ValueError(f"expected exactly one explicit {flag}")
    idx = indices[0]
    if args[idx] == flag:
        return idx + 1, int(args[idx + 1])
    return idx, int(args[idx].split("=", 1)[1])


def _set_value(args, idx: int, flag: str, value: int):
    args[idx] = f"{flag}={value}" if args[idx].startswith(flag + "=") else str(value)


def _patch_sampler(factor: int):
    orig = baseline.MixtureSampler.batch

    def grouped(self, batch_size, device, rank=0, world_size=1):
        return coalesced_draw(
            lambda small: orig(self, small, device, rank=rank, world_size=world_size),
            batch_size, factor,
        )

    baseline.MixtureSampler.batch = grouped


def _self_test():
    """Three CPU AdamW/Q15 steps on an actual tiny MoE, identical sampled rows."""
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits

    torch.set_num_threads(2)
    apply_qat_bits(4)
    cfg = T64CSConfig(
        vocab_size=128, max_seq_len=8, d_model=64, n_heads=2, n_kv_heads=1,
        head_dim=32, n_physical_layers=2, loops=2, n_groups=1,
        shared_ffn_hidden=64, num_experts=4, expert_ffn_hidden=64,
        top_k=1, capacity_factor=2.0, use_moe=True, use_engram=False,
        route_mode="per_step", kv_share_loops=True,
    )
    torch.manual_seed(1996)
    original = T64CSHybrid(cfg).train()
    original.set_qat_scale("q15")
    original.enable_qat(True)
    # Deserialize from a checkpoint-equivalent state, not the live object.
    memory_checkpoint = io.BytesIO()
    torch.save({"model": original.state_dict()}, memory_checkpoint)
    memory_checkpoint.seek(0)
    grouped = T64CSHybrid(cfg).train()
    grouped.load_state_dict(torch.load(memory_checkpoint, weights_only=True)["model"])
    grouped.set_qat_scale("q15")
    grouped.enable_qat(True)
    for model in (original, grouped):
        model.s2_no_sync = True
        model.collect_stats = False
    opts = [
        torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95),
                          eps=1e-8, weight_decay=0.1)
        for model in (original, grouped)
    ]

    def sampler(seed):
        rng = np.random.default_rng(seed)

        def draw(batch_size):
            # Same per-call source and position draw pattern as MixtureSampler.
            sources = rng.choice(3, size=batch_size, p=[0.17, 0.53, 0.30])
            rows = np.stack([
                np.random.default_rng(int(rng.integers(0, 1000000)) + int(src))
                .integers(2, cfg.vocab_size, size=11)
                for src in sources
            ])
            t = torch.from_numpy(rows.astype(np.int64))
            return t[:, 2:10], t[:, 3:11], t[:, :2]
        return draw

    max_loss_diff, max_param_diff = 0.0, 0.0
    for step in range(3):
        base_draw, fused_draw = sampler(100 + step), sampler(100 + step)
        small = [base_draw(2) for _ in range(2)]
        large = coalesced_draw(fused_draw, 4, 2)
        for part in range(3):
            assert torch.equal(large[part], torch.cat([s[part] for s in small], dim=0))
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        old_loss = 0
        for x, y, left in small:
            logits, aux = original(x, left_ctx=left)
            loss = (F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
                    + 0.01 * aux) / 2
            old_loss += loss.detach()
            loss.backward()
        logits, aux = grouped(large[0], left_ctx=large[2])
        new_loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), large[1].reshape(-1)) + 0.01 * aux
        new_loss.backward()
        max_loss_diff = max(max_loss_diff, abs(float((old_loss - new_loss).detach())))
        for model in (original, grouped):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        param_diff = max(float((a - b).abs().max().detach())
                         for a, b in zip(original.parameters(), grouped.parameters()))
        max_param_diff = max(max_param_diff, param_diff)
    result = {"steps": 3, "sampling_exact": True, "checkpoint_roundtrip": True, "max_loss_abs": max_loss_diff,
              "max_parameter_abs": max_param_diff, "loss_tolerance_bf16": 0.01,
              "parameter_tolerance_bf16": 0.01}
    print(json.dumps(result, sort_keys=True), flush=True)
    if not max_loss_diff < 0.01 or not max_param_diff < 0.01:
        raise AssertionError("coalesced Q15 MoE training exceeded BF16-scale tolerance")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--perf-coalesce", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--perf-recompile-limit", type=int, default=32)
    parser.add_argument("--perf-self-test", action="store_true")
    perf, rest = parser.parse_known_args()
    if perf.perf_self_test:
        _self_test()
        return
    if "--help" in rest or "-h" in rest:
        sys.argv = [sys.argv[0], *rest]
        baseline.main()
        return
    if not 8 <= perf.perf_recompile_limit <= 64:
        raise ValueError("--perf-recompile-limit must be 8..64")
    if perf.perf_coalesce != 1:
        forbidden = ("--window-replay", "--kd-cache", "--v2-corpus-root",
                     "--g2b-", "--replay-", "--general-root", "--g2b-production")
        if any(arg.startswith(forbidden) for arg in rest):
            raise ValueError("micro coalescing is admitted only for the ordinary MixtureSampler")
        if "--pinned-prefetch" not in rest or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("coalescing requires --pinned-prefetch and single-rank training")
        bs_pos, old_bs = _option_value(rest, "--batch-size")
        ga_pos, old_ga = _option_value(rest, "--grad-accum")
        if old_ga % perf.perf_coalesce:
            raise ValueError("coalescing requires divisible gradient accumulation")
        _set_value(rest, bs_pos, "--batch-size", old_bs * perf.perf_coalesce)
        _set_value(rest, ga_pos, "--grad-accum", old_ga // perf.perf_coalesce)
        _patch_sampler(perf.perf_coalesce)
        print(f"[perf] coalesce={perf.perf_coalesce} batch={old_bs}->{old_bs * perf.perf_coalesce}"
              f" accum={old_ga}->{old_ga // perf.perf_coalesce}; exact source draw order", flush=True)
    torch._dynamo.config.recompile_limit = perf.perf_recompile_limit
    print(f"[perf] dynamo_recompile_limit={perf.perf_recompile_limit}", flush=True)
    sys.argv = [sys.argv[0], *rest]
    baseline.main()


if __name__ == "__main__":
    main()
