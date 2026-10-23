#!/usr/bin/env python3
"""Seed-matched synthetic optimizer A/B, isolated child processes and JSON receipt.

Python is required for the PyTorch model/autograd/optimizer and stream APIs.
Never calls SSH or selects an unspecified accelerator. GPU runs are operator-only.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def compare_losses(baseline, optimized, atol, rtol):
    """Gate EVERY optimizer-step mean NLL and total loss, including warmup."""
    rows = []
    if len(baseline) != len(optimized) or not baseline:
        return False, rows
    for a, b in zip(baseline, optimized):
        valid = a["step"] == b["step"]
        deltas = {}
        for key in ("nll", "loss"):
            x, y = a[key], b[key]
            delta = abs(x - y)
            deltas[key] = delta
            valid &= math.isfinite(x) and math.isfinite(y) and delta <= atol + rtol * abs(x)
        valid &= bool(a["finite_grad"]) and bool(b["finite_grad"])
        rows.append({"step": a["step"], "pass": bool(valid), "abs_delta": deltas})
    return all(row["pass"] for row in rows), rows


def sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def worker(job):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
    from experiments.t64_quality import kernel_optimizations as K
    from experiments.t64_quality.train_t64cs import param_groups, build_optimizer
    from experiments.t64_quality.pinned_prefetch import prefetch_batches
    from experiments.t64_quality.triton_kernels_v1 import HAS_TRITON

    device = torch.device(job["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(job["cpu_threads"])
    seed = job["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg = T64CSConfig(**job["arch"])
    flags = job["flags"]
    K.validate_flags(flags, job["compile"])
    model = T64CSHybrid(cfg).to(device)
    model.enable_qat(job["qat"])
    model.device_telemetry = True
    # Fresh Engram is identity-initialized; perturb its V projection to exercise
    # table gradients immediately. These are synthetic probes, not quality runs.
    if model.engram is not None:
        model.engram.v_proj.weight.data.normal_(std=0.02)
        model.engram.device_telemetry = True
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = "static"
    context = K.apply_optimizations(model, cfg, flags, device, compile_mode=job["compile"])
    forward = model
    if job["compile"] == "model":
        forward = torch.compile(model, mode="max-autotune-no-cudagraphs")
    groups = param_groups(model, 0.1, 5.0)
    if device.type == "cuda" and "adamw_capturable" in flags:
        optimizer = torch.optim.AdamW(groups, lr=job["lr"], betas=(0.9, 0.95), eps=1e-8, fused=True, capturable=True)
    else:
        optimizer = build_optimizer("adamw", groups, job["lr"], 0.1, 1.0, device.type == "cuda")
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    b, s, accum = job["batch_size"], job["seq_len"], job["grad_accum"]
    left_len = max(2, max(cfg.engram_v2["orders"]) - 1) if cfg.engram_v2 else 2

    def draw():
        x = torch.randint(cfg.vocab_size, (b, s), generator=generator)
        y = torch.randint(cfg.vocab_size, (b, s), generator=generator)
        y[:, 0] = -100
        left = torch.randint(cfg.vocab_size, (b, left_len), generator=generator)
        return x, y, left

    model.train()
    rows, timed_seconds = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(job["warmup"] + job["steps"]):
        optimizer.zero_grad(set_to_none=True)
        nll_sum = torch.zeros((), device=device)
        loss_sum = torch.zeros((), device=device)
        sync(device)
        start = time.perf_counter()
        if "pinned_prefetch" in flags:
            batches = prefetch_batches(draw, accum, device)
        else:
            batches = (tuple(t.to(device) for t in draw()) for _ in range(accum))
        try:
            for micro, (x, y, left) in enumerate(batches):
                collect = not ("defer_telemetry" in flags) or (micro == accum - 1 and (step + 1) % job["log_every"] == 0)
                model.collect_stats = collect
                if model.engram is not None:
                    model.engram.collect_stats = collect
                with context.get("sdpa_ctx_fn", contextlib.nullcontext)():
                    with bf16_autocast(device):
                        logits, aux = forward(x, left_ctx=left)
                    # Baseline CE stays fp32 even outside autocast.
                    loss_fn = context.get("loss_fn")
                    nll = loss_fn(logits, y) if loss_fn else F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
                    loss = (nll + 0.01 * aux) / accum
                loss.backward()
                nll_sum += nll.detach() / accum
                loss_sum += loss.detach()
        finally:
            batches.close()
        if "flush_grads" in context:
            context["flush_grads"]()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sync(device)
        elapsed = time.perf_counter() - start
        if step >= job["warmup"]:
            timed_seconds.append(elapsed)
        row = {"step": step + 1, "warmup": step < job["warmup"], "nll": float(nll_sum),
               "loss": float(loss_sum), "finite_grad": bool(torch.isfinite(norm)),
               "seconds": elapsed, "tok_s": b * s * accum / elapsed,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        if not math.isfinite(row["nll"]) or not math.isfinite(row["loss"]):
            raise FloatingPointError(f"nonfinite loss at step {step + 1}")
        rows.append(row)
        if (step + 1) % job["log_every"] == 0 or step + 1 == job["warmup"] + job["steps"]:
            print(json.dumps({"arm": job["arm"], **row}), flush=True)
    report = {"state": "completed", "job": job, "rows": rows, "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "capabilities": {"triton": HAS_TRITON, "sdpa_gqa_api": K.HAS_SDPA_GQA,
                               "grouped_mm_api": hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm")},
              "tok_s": b * s * accum * job["steps"] / sum(timed_seconds),
              "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "model_parameters": sum(p.numel() for p in model.parameters()), "arch": asdict(cfg)}
    atomic_json(job["result"], report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--device", required="--worker" not in sys.argv, help="Explicit cpu, mps, cuda:0 or cuda:1; never auto-select")
    parser.add_argument("--preset", choices=("conservative", "aggressive"), default="conservative")
    parser.add_argument("--model", choices=("a2_moe", "cdb3_dense", "tiny"), default="a2_moe")
    parser.add_argument("--arch-json", type=Path, help="JSON architecture overrides (no checkpoint/data reads)")
    parser.add_argument("--flags", help="Replace preset with comma-separated flags; empty string = baseline vs baseline")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--seed", type=int, default=1997)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--compile", choices=("off", "model"), default="off")
    parser.add_argument("--no-qat", action="store_true")
    parser.add_argument("--loss-atol", type=float)
    parser.add_argument("--loss-rtol", type=float)
    parser.add_argument("--output", type=Path, default=Path("opt_ab_receipt.json"))
    args = parser.parse_args()
    if args.worker:
        job = json.loads(args.worker.read_text())
        try:
            worker(job)
        except Exception as exc:
            atomic_json(job["result"], {"state": "failed", "error": f"{type(exc).__name__}: {exc}", "job": job})
            raise
        return
    from experiments.t64_quality import kernel_optimizations as K
    from experiments.t64_quality.bench_step import PRESET_ARCHS, PRESET_BATCH
    if args.device not in {"cpu", "mps", "cuda:0", "cuda:1"}:
        parser.error("select cpu, mps, cuda:0 or cuda:1 explicitly; GPU2 is outside this window")
    if min(args.steps, args.log_every, args.cpu_threads) < 1 or args.warmup < 0:
        parser.error("steps/log-every/cpu-threads must be positive; warmup >= 0")
    if args.model == "tiny":
        arch = dict(PRESET_ARCHS["a2_moe"], vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2,
                    head_dim=16, max_seq_len=32, n_groups=1, n_physical_layers=1, loops_per_group=[2],
                    shared_ffn_hidden=128, expert_ffn_hidden=128, num_experts=4,
                    engram_v2=dict(orders=[2, 3], heads=2, d_head=16, rows=[257, 263], table_bits=4, seed=0))
        batch = (2, 8, 2)
    else:
        arch, batch = dict(PRESET_ARCHS[args.model]), PRESET_BATCH[args.model]
    if args.arch_json:
        arch.update(json.loads(args.arch_json.read_text()))
    preset = json.loads(Path(__file__).with_name(args.preset + ".json").read_text())
    flags = preset["flags"] if args.flags is None else [f.strip() for f in args.flags.split(",") if f.strip()]
    flags = [f for f in flags if not (f.startswith("moe_") and not arch.get("use_moe"))]
    K.validate_flags(flags, args.compile)
    b, s, accum = [default if value is None else value for value, default in
                   zip((args.batch_size, args.seq_len, args.grad_accum), batch)]
    if min(b, accum) < 1 or s < 2 or s > arch["max_seq_len"]:
        parser.error("batch/accum must be positive and 2 <= seq <= max_seq_len")
    output = args.output.resolve()
    artifacts = output.parent / (output.stem + "_arms")
    if output.exists() or artifacts.exists():
        parser.error("output or arm directory already exists; choose a fresh receipt path")
    artifacts.mkdir(parents=True)
    (artifacts / "README.md").write_text("Synthetic baseline/optimized A/B jobs and per-step results for " + output.name +
        ". Each arm runs in a separate process. No checkpoint or corpus inputs. See parent receipt for parity/provenance.\n", encoding="utf-8")
    atol = args.loss_atol if args.loss_atol is not None else (0.005 if args.device.startswith("cuda") else 1e-4)
    rtol = args.loss_rtol if args.loss_rtol is not None else (0.001 if args.device.startswith("cuda") else 1e-4)
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0:
        parser.error("loss tolerances must be finite and nonnegative")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    receipt = {"state": "running", "commit": commit, "dirty": dirty, "preset": preset,
               "started_pacific": datetime.now().astimezone().isoformat(),
               "evidence": "synthetic-host-training", "loss_gate": {"atol": atol, "rtol": rtol}, "arms": {}}
    atomic_json(output, receipt)
    for arm in ("baseline", "optimized"):
        result = artifacts / (arm + ".json")
        job = dict(arm=arm, flags=[] if arm == "baseline" else flags, arch=arch, device=args.device,
                   seed=args.seed, steps=args.steps, warmup=args.warmup, batch_size=b, seq_len=s,
                   grad_accum=accum, qat=not args.no_qat, compile=args.compile, lr=args.lr,
                   log_every=args.log_every, cpu_threads=args.cpu_threads, result=str(result))
        job_file = artifacts / (arm + "_job.json")
        atomic_json(job_file, job)
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(job_file)], cwd=ROOT).returncode
        arm_result = json.loads(result.read_text()) if result.exists() else {"state": "failed", "error": "worker produced no receipt"}
        receipt["arms"][arm] = arm_result
        if code != 0 or arm_result["state"] != "completed":
            receipt.update(state="failed", parity="FAIL")
            atomic_json(output, receipt)
            print(f"FAIL {arm}: {arm_result.get('error', code)}", flush=True)
            raise SystemExit(1)
    a, b = receipt["arms"]["baseline"], receipt["arms"]["optimized"]
    passed, rows = compare_losses(a["rows"], b["rows"], atol, rtol)
    receipt.update(state="completed", parity="PASS" if passed else "FAIL", comparisons=rows, speedup=b["tok_s"] / a["tok_s"])
    atomic_json(output, receipt)
    print(f"{receipt['parity']} baseline={a['tok_s']:.1f} optimized={b['tok_s']:.1f} tok/s speedup={receipt['speedup']:.3f} receipt={output}", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
