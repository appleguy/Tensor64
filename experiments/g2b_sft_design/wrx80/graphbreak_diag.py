"""Profile a short compiled, checkpoint-backed T64-CS update window on GPU0."""

import argparse
import json
import random
import sqlite3
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from torch.profiler import ProfilerActivity, profile

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast


def _breaks(explanation):
    rows = []
    for reason in explanation.break_reasons:
        frames = [f"{frame.filename}:{frame.lineno} in {frame.name}" for frame in reason.user_stack]
        rows.append({"reason": reason.reason, "source": frames})
    return rows


def _reference_rates(path):
    rates = {"stable": [], "decay": []}
    if not path or not Path(path).is_file():
        return {"stable_mean_tok_s": None, "decay_mean_tok_s": None}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                phase = row.get("g2b_production", {}).get("phase")
                rate = row.get("tok_s")
                if phase in rates and isinstance(rate, (int, float)) and 0 < rate < 1_000_000:
                    rates[phase].append(float(rate))
            except (json.JSONDecodeError, AttributeError):
                continue
    return {f"{phase}_mean_tok_s": statistics.fmean(values) if values else None
            for phase, values in rates.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--p2-store", type=Path, required=True)
    parser.add_argument("--p2-sha", required=True)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1996)
    parser.add_argument("--warmup-steps", type=int, default=20,
                        help="Exclude compile and warmup from the reported steady-state rate")
    parser.add_argument("--profile-step", type=int, default=80)
    parser.add_argument("--profile-steps", type=int, default=2)
    parser.add_argument("--moe-dispatch", choices=("legacy", "static"), default="static")
    args = parser.parse_args()
    if (args.steps < 1 or args.warmup_steps < 0 or args.profile_steps < 1
            or args.profile_step <= args.warmup_steps
            or args.profile_step + args.profile_steps > args.steps):
        parser.error("invalid training or profiler window")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"])).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled", False)))
    del ck
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = args.moe_dispatch
    model.train()
    model.device_telemetry = True
    model.s2_no_sync = True
    model.moe_telemetry_log_only = True
    if model.engram is not None and hasattr(model.engram, "device_telemetry"):
        model.engram.device_telemetry = True
    model.collect_stats = True

    from experiments.g2b_sft_design.p2_general_store import P2GeneralStore
    store = P2GeneralStore(args.p2_store, args.p2_sha)
    db = sqlite3.connect(store.path.as_uri() + "?mode=ro", uri=True)
    eligible = np.fromiter((row[0] for row in db.execute(
        "SELECT ordinal FROM documents WHERE token_count > ?", (args.seq_len,))), dtype=np.int64)
    if not len(eligible):
        raise ValueError("P2 store has no documents long enough for the requested sequence")

    batch_rng = random.Random(args.seed)

    def batch():
        xs, ys = [], []
        for _ in range(args.batch_size):
            ordinal = int(batch_rng.choice(eligible))
            raw = db.execute("SELECT tokens FROM documents WHERE ordinal=?", (ordinal,)).fetchone()[0]
            doc = np.frombuffer(raw, dtype="<u2")
            start = batch_rng.randrange(len(doc) - args.seq_len)
            window = torch.from_numpy(doc[start:start + args.seq_len + 1].astype(np.int64, copy=True))
            xs.append(window[:-1])
            ys.append(window[1:])
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    tokens, targets = batch()
    explanation = torch._dynamo.explain(model)(tokens)
    graph_breaks = _breaks(explanation)
    graph_break_count = explanation.graph_break_count
    del explanation
    torch._dynamo.reset()
    compiled = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.1, fused=True)
    args.out.mkdir(parents=True, exist_ok=True)
    training_log = args.out / "training.log"
    profiler = None
    profile_result = None
    torch.cuda.synchronize()
    began = time.perf_counter()
    steady_started = None
    steady_elapsed = None
    steady_rate = None
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    profile_wall = 0.0
    for step in range(args.steps):
        if step == args.warmup_steps:
            torch.cuda.synchronize()
            steady_started = time.perf_counter()
        if step == args.profile_step:
            torch.cuda.synchronize()
            steady_elapsed = time.perf_counter() - steady_started
            steady_steps = step - args.warmup_steps
            steady_rate = steady_steps * tokens_per_step / max(steady_elapsed, 1e-6)
            profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                               record_shapes=False, with_flops=False)
            profiler.__enter__()
            torch.cuda.synchronize()
            profile_began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            tokens, targets = batch()
            model.collect_stats = micro == args.grad_accum - 1 and step % 20 == 19
            if model.engram is not None:
                model.engram.collect_stats = model.collect_stats
            with bf16_autocast(device):
                logits, aux = compiled(tokens)
                nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss = (nll + 0.01 * aux) / args.grad_accum
            loss.backward()
        optimizer.step()
        if step % 20 == 19:
            (args.out / "progress.json").write_text(json.dumps({"step": step + 1,
                "tokens_seen": (step + 1) * args.batch_size * args.seq_len * args.grad_accum}) + "\n",
                encoding="utf-8")
        if model.collect_stats:
            model.stats_for_log()
        if profiler is not None and step + 1 == args.profile_step + args.profile_steps:
            torch.cuda.synchronize()
            profile_wall = time.perf_counter() - profile_began
            profiler.__exit__(None, None, None)
            profiler.export_chrome_trace(str(args.out / "trace.json"))
            profile_result = profiler
            profiler = None
    torch.cuda.synchronize()
    wall = time.perf_counter() - began
    db.close()
    events = profile_result.key_averages() if profile_result is not None else None
    prof_path = args.out / "trace.json"
    summary_path = args.out / "profiler-summary.json"
    if events is None:
        # Keep a JSON summary even if profiling did not produce events.
        kernel_rows = []
    else:
        kernel_rows = []
        for event in events:
            cuda_us = getattr(event, "self_device_time_total", getattr(event, "self_cuda_time_total", 0.0))
            if cuda_us > 0:
                kernel_rows.append({"name": event.key, "count": event.count,
                                    "self_cuda_us": cuda_us, "self_cpu_us": event.self_cpu_time_total})
        kernel_rows.sort(key=lambda row: -row["self_cuda_us"])
    reference_rates = _reference_rates(args.progress)
    result_rate = args.steps * tokens_per_step / wall
    training_log.write_text(json.dumps({
        "phase": "steady_state",
        "seed": args.seed,
        "dispatch_mode": args.moe_dispatch,
        "warmup_steps": args.warmup_steps,
        "measured_start_step": args.warmup_steps,
        "measured_end_step": args.profile_step,
        "optimizer_steps": args.profile_step - args.warmup_steps,
        "tokens": (args.profile_step - args.warmup_steps) * tokens_per_step,
        "elapsed_seconds": steady_elapsed,
        "tok_s": steady_rate,
    }, indent=2) + "\n", encoding="utf-8")
    fixed_comparison = None
    if args.baseline_summary and args.baseline_summary.is_file():
        baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
        baseline_rate = baseline.get("tokens_per_second")
        pre_decay_rate = reference_rates.get("stable_mean_tok_s")
        fixed_comparison = {
            "job115_tok_s": baseline_rate,
            "seed1996_pre_decay_tok_s": pre_decay_rate,
            "ratio_to_job115": result_rate / baseline_rate if baseline_rate else None,
            "gain_pct_vs_job115": 100 * (result_rate / baseline_rate - 1) if baseline_rate else None,
            "ratio_to_pre_decay": result_rate / pre_decay_rate if pre_decay_rate else None,
            "gain_pct_vs_pre_decay": 100 * (result_rate / pre_decay_rate - 1) if pre_decay_rate else None,
        }
    result = {
        "steps": args.steps, "tokens_per_step": args.batch_size * args.seq_len * args.grad_accum,
        "tokens_per_second": result_rate,
        "steady_state_tokens_per_second": steady_rate,
        "dispatch_mode": args.moe_dispatch, "seed": args.seed,
        "warmup_steps": args.warmup_steps,
        "compiled": True, "profiler_steps": args.profile_steps,
        "p2_store_sha256": args.p2_sha,
        "wall_seconds": wall, "profile_window_seconds": profile_wall,
        "profile_trace": str(prof_path), "profile_key_averages": kernel_rows[:200],
        "graph_break_count": graph_break_count,
        "graph_breaks": graph_breaks, "reference_rates": reference_rates,
        "job115_comparison": fixed_comparison,
    }
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
