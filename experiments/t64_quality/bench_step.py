#!/usr/bin/env python3
"""Synthetic step benchmark and profiler harness for T64-CS Hybrid (CDB3 Dense & A2 MoE).

Measures steady-state training throughput (tokens/s), step latency (ms), peak device memory,
analytic/profiler kernel launch counts, and top-20 kernels by device time on synthetic batches
matching the exact A2 MoE and CDB3 Dense shapes from train_t64cs.py.

All kernel/library optimization flags are default-OFF and mirror train_t64cs.py.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
from experiments.t64_quality.train_t64cs import build_optimizer, param_groups

PRESET_ARCHS: Dict[str, Dict[str, Any]] = {
    "a2_moe": {
        "vocab_size": 8192,
        "d_model": 512,
        "n_heads": 8,
        "n_kv_heads": 2,
        "head_dim": 64,
        "max_seq_len": 512,
        "n_groups": 5,
        "loops": 2,
        "loops_per_group": (2, 2, 2, 2, 2),
        "n_physical_layers": 2,
        "shared_ffn_hidden": 704,
        "use_moe": True,
        "num_experts": 10,
        "expert_ffn_hidden": 640,
        "top_k": 1,
        "capacity_factor": 2.0,
        "route_mode": "per_layer",
        "moe_route_source": "prev_token_early",
        "moe_telemetry": True,
        "moe_top1_raw_gate": True,
        "kv_share_loops": True,
        "core_resident": False,
        "use_engram": False,
        "engram_after_step": 0,
        "engram_v2": {
            "d_head": 64,
            "heads": 4,
            "orders": [2, 3],
            "rows": [1179648, 1966080],
            "seed": 0,
            "table_bits": 4,
        },
    },
    "cdb3_dense": {
        "vocab_size": 8192,
        "d_model": 512,
        "n_heads": 8,
        "n_kv_heads": 2,
        "head_dim": 64,
        "max_seq_len": 512,
        "n_groups": 5,
        "loops": 2,
        "loops_per_group": (2, 2, 2, 2, 2),
        "n_physical_layers": 2,
        "shared_ffn_hidden": 1344,
        "use_moe": False,
        "num_experts": 32,
        "expert_ffn_hidden": 384,
        "top_k": 2,
        "capacity_factor": 1.5,
        "route_mode": "per_step",
        "moe_route_source": "current",
        "moe_telemetry": False,
        "moe_top1_raw_gate": False,
        "kv_share_loops": True,
        "core_resident": False,
        "use_engram": False,
        "engram_after_step": 0,
        "engram_v2": {
            "d_head": 64,
            "heads": 4,
            "orders": [2, 3],
            "rows": [1179648, 1966080],
            "seed": 0,
            "table_bits": 4,
        },
    },
}

PRESET_BATCH: Dict[str, Tuple[int, int, int]] = {
    "a2_moe": (32, 256, 16),     # B=32, S=256, accum=16 -> 131,072 tok/step
    "cdb3_dense": (64, 256, 8),  # B=64, S=256, accum=8  -> 131,072 tok/step
}

from experiments.t64_quality.kernel_optimizations import MODEL_OPT_FLAGS

ALL_OPT_FLAGS = tuple(sorted(MODEL_OPT_FLAGS | {"compile_model", "compile_reduce_overhead", "compile_max_autotune"}))


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_memory_gb(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return round(torch.mps.current_allocated_memory() / 1e9, 3)
    return None


def parse_flags_arg(raw: str) -> List[str]:
    if not raw or raw.strip() in ("none", "off", "baseline"):
        return []
    flags = [f.strip() for f in raw.split(",") if f.strip()]
    unknown = [f for f in flags if f not in ALL_OPT_FLAGS]
    if unknown:
        raise ValueError(f"Unknown --flags {unknown}; valid flags: {ALL_OPT_FLAGS}")
    return flags


def analytic_step_estimate(cfg: T64CSConfig, batch_size: int, seq_len: int, grad_accum: int, qat: bool) -> Dict[str, Any]:
    """Analytic per-step kernel launch count and HBM byte traffic estimate from code structure."""
    b, s, d = batch_size, seq_len, cfg.d_model
    n = b * s
    steps = cfg.n_steps  # 20 for CDB3 / A2
    kv_share = cfg.kv_share_loops
    loops = cfg.loops
    r0_steps = steps // loops if kv_share else steps
    r_later_steps = steps - r0_steps

    # 1. Per-microbatch Forward launch counts (eager baseline)
    # Attention: RMSNorm (5 ops) + QKV linear (3 at r=0, 1 at r>0) + QAT tile (4 at r=0, 2 at r>0, ~10 ops each)
    # + RoPE (8 ops) + repeat_interleave (2 at r=0, 2 at r>0) + SDPA (1) + o_proj (1) + residual add (2)
    qat_ops_per_weight = 10 if qat else 0
    attn_launches_r0 = 5 + 3 + (4 * qat_ops_per_weight) + 8 + 2 + 1 + 1 + 2
    attn_launches_rl = 5 + 1 + (2 * qat_ops_per_weight) + 8 + 2 + 1 + 1 + 2
    attn_fwd = r0_steps * attn_launches_r0 + r_later_steps * attn_launches_rl

    # Shared FFN: RMSNorm (5) + gate/up/down linear (3) + QAT (3 * qat_ops) + silu + mul + residual add (3)
    ffn_fwd = steps * (5 + 3 + 3 * qat_ops_per_weight + 3)

    # MoE (if enabled):
    moe_fwd = 0
    moe_syncs_per_micro = 0
    if cfg.use_moe:
        n_routed = cfg.n_groups * cfg.n_physical_layers if cfg.route_mode == "per_layer" else steps
        # Router: float cast (2) + linear (1) + softmax (1) + topk (1) + mean (1) + norm (3) + one_hot/balance (6) + logsumexp (3)
        router_launches = n_routed * 18
        # StreamedExpertPool static dispatch (20 calls):
        # arange + one_hot + to + cumsum + sub + gather + lt + where + mul + zeros + cast + index_add_
        # + _fq_stacked x2 (2 * 12 ops if qat) + bmm + split + silu + mul + bmm + cat + zeros + index + mul + mul + index_add_ + mean + rms (5)
        pool_launches = steps * (26 + (24 if qat else 0))
        # _record_moe_telemetry if moe_telemetry=True: 10 routed steps x (bincount + log + sum + item + clamp + item + 3x _window_hits + 3x item)
        tele_launches = (n_routed * 35) if cfg.moe_telemetry else 0
        moe_syncs_per_micro = (n_routed * 5) if cfg.moe_telemetry else 0
        moe_fwd = router_launches + pool_launches + tele_launches

    # Engram v2 (if enabled):
    engram_fwd = 0
    if cfg.engram_v2 is not None:
        orders = cfg.engram_v2.get("orders", (2, 3))
        heads = cfg.engram_v2.get("heads", 4)
        n_tables = len(orders) * heads
        # Hash indices: ~9 ops per (order, head) + cat
        hash_ops = sum((o * 3 + 6) * heads for o in orders) + 2
        # Gather + row fake_quant (9 ops/table if qat) + cat + k/v linear + 2x qat + 2x RMSNorm (10) + mul/sum/scale/sigmoid (5) + gate_mul/add (2)
        gather_ops = n_tables * (1 + (9 if qat else 0)) + 1 + 2 + 2 * qat_ops_per_weight + 17
        # touched boolean scatter (8) + telemetry histc/mean (12)
        tele_ops = n_tables * 2 + 12
        engram_fwd = hash_ops + gather_ops + tele_ops

    # Embedding + final_norm + lm_head + fp32 cast + cross_entropy + finite_guard
    head_fwd = (1 + qat_ops_per_weight) + 5 + 1 + 2 + 4 + 4
    fwd_launches_per_micro = attn_fwd + ffn_fwd + moe_fwd + engram_fwd + head_fwd
    # Backward is ~1.8x forward kernel launches (without telemetry ops)
    bwd_launches_per_micro = int(1.8 * (attn_fwd + ffn_fwd + (moe_fwd - (50 * 7 if (cfg.use_moe and cfg.moe_telemetry) else 0)) + head_fwd) + 40)
    # Optimizer + clip_grad_norm
    opt_launches = 120  # clip_grad_norm + fused AdamW multi-tensor kernels

    total_launches_per_step = grad_accum * (fwd_launches_per_micro + bwd_launches_per_micro) + opt_launches

    # 2. HBM Byte Traffic Estimate per Step (analytic lower bound on tensor reads/writes)
    # Activation bytes per micro-batch (bf16 = 2B)
    act_attn_bytes = steps * n * d * 2 * 14  # norms, QKV, RoPE, repeat_interleave KV, SDPA, O, residuals (fwd+bwd)
    act_ffn_bytes = steps * n * (d + 3 * cfg.shared_ffn_hidden) * 2 * 6
    act_moe_bytes = 0
    if cfg.use_moe:
        cap = math.ceil(cfg.capacity_factor * n * cfg.top_k / cfg.num_experts)
        e_slots = cfg.num_experts * cap
        # Padded expert buffers: (e_slots, d), (e_slots, 2*F), (e_slots, F), (e_slots, d) in fwd+bwd
        act_moe_bytes = steps * e_slots * (2 * d + 3 * cfg.expert_ffn_hidden) * 2 * 6
        if qat:
            # _fq_stacked reads/writes (E, d, 2F) and (E, F, d) multiple times per step
            w_moe_elems = cfg.num_experts * 3 * d * cfg.expert_ffn_hidden
            act_moe_bytes += steps * w_moe_elems * 2 * 12

    # Logits + CE bytes per micro-batch: bf16 logits (n * V * 2) + fp32 cast (n * V * 4) + CE fwd/bwd (n * V * 10)
    logits_ce_bytes = n * cfg.vocab_size * 16

    # Engram v2 dense embedding backward + grad clip + AdamW traffic on 805.3M params!
    engram_table_params = 0
    if cfg.engram_v2 is not None:
        from experiments.t64_quality.engram_v2 import next_prime
        rows = cfg.engram_v2.get("rows", [1179648, 1966080])
        heads = cfg.engram_v2.get("heads", 4)
        dh = cfg.engram_v2.get("d_head", 64)
        engram_table_params = sum(next_prime(r) * heads * dh for r in rows)
    # Dense embedding_dense_backward accumulates into fp32 p.grad (4B) each micro-batch (~8B R+W per param per micro-batch)
    engram_bwd_bytes_per_micro = engram_table_params * 8
    # Grad clip (R+R+W = 12B/param) + AdamW step (param, grad, m, v R+W = 28B/param) once per optimizer step
    engram_opt_bytes_per_step = engram_table_params * 40

    total_hbm_bytes_per_step = (
        grad_accum * (act_attn_bytes + act_ffn_bytes + act_moe_bytes + logits_ce_bytes + engram_bwd_bytes_per_micro)
        + engram_opt_bytes_per_step
    )

    return {
        "tokens_per_step": n * grad_accum,
        "tokens_per_micro": n,
        "effective_steps": steps,
        "fwd_launches_per_micro_est": fwd_launches_per_micro,
        "bwd_launches_per_micro_est": bwd_launches_per_micro,
        "total_launches_per_step_est": total_launches_per_step,
        "cuda_stream_syncs_per_step_est": grad_accum * moe_syncs_per_micro,
        "hbm_gb_per_step_est": round(total_hbm_bytes_per_step / 1e9, 2),
        "breakdown_hbm_gb_per_step": {
            "attention_act_gb": round(grad_accum * act_attn_bytes / 1e9, 2),
            "shared_ffn_act_gb": round(grad_accum * act_ffn_bytes / 1e9, 2),
            "moe_padded_act_and_qat_gb": round(grad_accum * act_moe_bytes / 1e9, 2),
            "logits_fp32_ce_gb": round(grad_accum * logits_ce_bytes / 1e9, 2),
            "engram_dense_grad_accum_gb": round(grad_accum * engram_bwd_bytes_per_micro / 1e9, 2),
            "engram_clip_and_adamw_gb": round(engram_opt_bytes_per_step / 1e9, 2),
        },
    }


def make_synthetic_batches(
    num_batches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    left_len: int,
    device: torch.device,
    seed: int = 1996,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        x = torch.randint(0, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long).to(device)
        y = torch.randint(0, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long).to(device)
        left = torch.randint(0, vocab_size, (batch_size, left_len), generator=g, dtype=torch.long).to(device)
        batches.append((x, y, left))
    return batches


def main() -> None:
    ap = argparse.ArgumentParser(description="T64-CS Hybrid synthetic step benchmark and profiler")
    ap.add_argument("--preset", choices=tuple(PRESET_ARCHS), default="a2_moe",
                    help="Model/batch preset: a2_moe (B=32,S=256,accum=16) or cdb3_dense (B=64,S=256,accum=8)")
    ap.add_argument("--arch", type=str, default=None, help="Optional JSON overrides on top of --preset")
    ap.add_argument("--arch-file", type=Path, help="Architecture JSON file (overrides --preset before --arch)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=2, help="Warmup optimizer steps before timing")
    ap.add_argument("--steps", type=int, default=5, help="Timed optimizer steps")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--qat", action="store_true", default=True, help="Enable INT4 tile QAT (default True)")
    ap.add_argument("--no-qat", dest="qat", action="store_false", help="Disable INT4 tile QAT")
    ap.add_argument("--qat-scale", choices=("fp32", "q15"), default="fp32")
    ap.add_argument("--moe-dispatch", choices=("legacy", "static"), default="static")
    ap.add_argument("--device-telemetry", action="store_true", default=True)
    ap.add_argument("--defer-stats", action="store_true", default=False)
    ap.add_argument("--compile", choices=("off", "block", "model"), default="off")
    ap.add_argument("--compile-mode", type=str, default=None)
    ap.add_argument("--jit-eltwise", nargs="?", const="rms,rope,swiglu", default=None)
    ap.add_argument("--flags", type=str, default="",
                    help="Comma-separated optimization flags (see ALL_OPT_FLAGS)")
    ap.add_argument("--tiny-tables", action="store_true",
                    help="Use 4099-row Engram tables for fast CPU/MPS smoke/numerics runs")
    ap.add_argument("--profile-dir", type=Path, default=None,
                    help="Run torch.profiler on the first timed step and write top-20 kernels + summary.json")
    ap.add_argument("--analytic-only", action="store_true",
                    help="Print analytic launch-count and HBM byte-traffic report without running steps")
    ap.add_argument("--seed", type=int, default=1997)
    ap.add_argument("--out", type=Path, help="Save the full JSON measurement receipt")
    ap.add_argument("--samples-jsonl", type=Path, help="Append per-step progress, including warmup")
    args = ap.parse_args()

    opt_flags = parse_flags_arg(args.flags)
    arch_dict = json.loads(json.dumps(PRESET_ARCHS[args.preset]))
    if args.tiny_tables and arch_dict.get("engram_v2") is not None:
        arch_dict["engram_v2"]["rows"] = [4099, 4099]
    if args.arch_file:
        arch_dict.update(json.loads(args.arch_file.read_text(encoding="utf-8")))
    if args.arch:
        arch_dict.update(json.loads(args.arch))

    b_default, s_default, a_default = PRESET_BATCH[args.preset]
    batch_size = args.batch_size or b_default
    seq_len = args.seq_len or s_default
    grad_accum = args.grad_accum or a_default

    cfg = T64CSConfig(**arch_dict)
    analytic = analytic_step_estimate(cfg, batch_size, seq_len, grad_accum, args.qat)
    if args.analytic_only:
        print(json.dumps({"preset": args.preset, "qat": args.qat, "analytic": analytic}, indent=2))
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.init()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model = T64CSHybrid(cfg).to(device)
    model.enable_qat(args.qat)
    model.set_qat_scale(args.qat_scale)
    model.device_telemetry = bool(args.device_telemetry)
    if model.engram is not None and hasattr(model.engram, "device_telemetry"):
        model.engram.device_telemetry = bool(args.device_telemetry)
    model.moe_dispatch = args.moe_dispatch
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = args.moe_dispatch

    if args.jit_eltwise or "jit_eltwise" in opt_flags:
        from experiments.t64_quality import eltwise_jit
        eltwise_jit.enable(args.jit_eltwise or "rms,rope,swiglu")

    # Apply kernel_optimizations flags if module is present
    opt_ctx: Dict[str, Any] = {}
    if opt_flags:
        from experiments.t64_quality import kernel_optimizations as kopt
        compile_requested = args.compile != "off" or args.compile_mode is not None or any(f.startswith("compile_") for f in opt_flags)
        model_flags = [f for f in opt_flags if not f.startswith("compile_")]
        opt_ctx = kopt.apply_optimizations(model, cfg, model_flags, device=device, compile_mode="model" if compile_requested else "off")

    fwd_model: Any = model
    compile_mode = args.compile_mode
    if "compile_reduce_overhead" in opt_flags:
        compile_mode = "reduce-overhead"
    elif "compile_max_autotune" in opt_flags:
        compile_mode = "max-autotune-no-cudagraphs"
    if args.compile == "block":
        model.enable_compile_block()
    elif args.compile == "model" or "compile_model" in opt_flags or compile_mode is not None:
        ckw: Dict[str, Any] = {}
        if compile_mode:
            ckw["mode"] = compile_mode
        fwd_model = torch.compile(model, **ckw)

    groups = param_groups(model, 0.1, 5.0)
    use_fused = device.type == "cuda"
    if "adamw_capturable" in opt_flags and device.type == "cuda":
        opt = torch.optim.AdamW(groups, lr=2e-3, betas=(0.9, 0.95), eps=1e-8, fused=True, capturable=True)
    else:
        opt = build_optimizer("adamw", groups, 2e-3, 0.1, 1.0, use_fused)

    left_len = max(2, max(cfg.engram_v2.get("orders", (2, 3))) - 1) if cfg.engram_v2 else 2
    batch_device = torch.device("cpu") if "pinned_prefetch" in opt_flags else device
    batches = make_synthetic_batches(max(4, grad_accum), batch_size, seq_len, cfg.vocab_size, left_len, batch_device, args.seed)
    loss_fn = opt_ctx.get("loss_fn")

    model.train()
    total_steps = args.warmup + args.steps
    step_times_ms: List[float] = []
    last_loss = 0.0
    last_aux = 0.0
    last_gnorm = 0.0
    top20_kernels: List[Dict[str, Any]] = []

    for step in range(total_steps):
        is_profiled = args.profile_dir is not None and step == args.warmup
        prof_ctx = contextlib.nullcontext()
        if is_profiled:
            args.profile_dir.mkdir(parents=True, exist_ok=True)
            acts = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                acts.append(torch.profiler.ProfilerActivity.CUDA)
            prof_ctx = torch.profiler.profile(activities=acts, record_shapes=False)

        sync_device(device)
        t_s = time.perf_counter()
        with prof_ctx as prof:
            opt.zero_grad(set_to_none=True)
            step_batches = iter(batches[micro % len(batches)] for micro in range(grad_accum))
            if "pinned_prefetch" in opt_flags:
                from experiments.t64_quality.pinned_prefetch import prefetch_batches
                cpu_batches = step_batches
                step_batches = prefetch_batches(lambda: next(cpu_batches), grad_accum, device)
            for micro, (x, y, left) in enumerate(step_batches):
                if args.defer_stats or args.device_telemetry or "defer_telemetry" in opt_flags:
                    collect = bool(micro == grad_accum - 1)
                    model.collect_stats = collect
                    if model.engram is not None:
                        model.engram.collect_stats = collect
                with opt_ctx.get("sdpa_ctx_fn", contextlib.nullcontext)():
                    with bf16_autocast(device):
                        logits, aux = fwd_model(x, left_ctx=left)
                        if loss_fn is not None:
                            nll = loss_fn(logits, y)
                        else:
                            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
                    loss = (nll + 0.01 * aux) / grad_accum
                loss.backward()
            if "flush_grads" in opt_ctx:
                opt_ctx["flush_grads"]()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sync_device(device)
        elapsed_ms = (time.perf_counter() - t_s) * 1e3

        if args.samples_jsonl:
            with args.samples_jsonl.open("a", encoding="utf-8") as samples:
                samples.write(json.dumps({"step": step, "warmup": step < args.warmup,
                                          "elapsed_ms": elapsed_ms}) + "\n")

        if step >= args.warmup:
            step_times_ms.append(elapsed_ms)
            last_loss = float(nll.detach().item())
            last_aux = float(aux.detach().item())
            last_gnorm = float(gnorm.detach().item())

        if is_profiled and prof is not None:
            if device.type == "cuda":
                prof.export_chrome_trace(str(args.profile_dir / "trace.json"))
            rows = []
            for e in prof.key_averages():
                cuda_us = getattr(e, "self_device_time_total", None)
                if cuda_us is None:
                    cuda_us = getattr(e, "self_cuda_time_total", 0)
                rows.append({
                    "name": e.key,
                    "count": e.count,
                    "self_cuda_us": cuda_us,
                    "self_cpu_us": e.self_cpu_time_total,
                })
            sort_key = "self_cuda_us" if device.type == "cuda" else "self_cpu_us"
            rows.sort(key=lambda r: -r[sort_key])
            top20_kernels = rows[:20]
            (args.profile_dir / "summary.json").write_text(
                json.dumps({"step": step, "wall_ms": elapsed_ms, "top20": top20_kernels}, indent=2),
                encoding="utf-8",
            )

    tokens_per_step = batch_size * seq_len * grad_accum
    mean_step_ms = sum(step_times_ms) / max(1, len(step_times_ms))
    median_step_ms = statistics.median(step_times_ms) if step_times_ms else 0.0
    tok_s_mean = round(tokens_per_step / (mean_step_ms / 1e3), 1) if mean_step_ms > 0 else 0.0
    tok_s_median = round(tokens_per_step / (median_step_ms / 1e3), 1) if median_step_ms > 0 else 0.0

    report = {
        "preset": args.preset,
        "device": str(device),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "qat": args.qat,
        "qat_scale": args.qat_scale,
        "seed": args.seed,
        "arch_config": arch_dict,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "moe_dispatch": args.moe_dispatch,
        "compile": args.compile,
        "compile_mode": compile_mode,
        "flags": opt_flags,
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "step_times_ms": [round(t, 2) for t in step_times_ms],
        "mean_step_ms": round(mean_step_ms, 2),
        "median_step_ms": round(median_step_ms, 2),
        "ms_per_micro": round(mean_step_ms / grad_accum, 2),
        "tok_s_mean": tok_s_mean,
        "tok_s_median": tok_s_median,
        "peak_mem_gb": peak_memory_gb(device),
        "last_loss": round(last_loss, 4),
        "last_aux": round(last_aux, 4),
        "last_grad_norm": round(last_gnorm, 4),
        "analytic": analytic,
    }
    if top20_kernels:
        report["top20_kernels"] = top20_kernels
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
