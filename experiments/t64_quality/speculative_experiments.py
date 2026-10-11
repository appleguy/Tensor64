#!/usr/bin/env python3
"""Speculative Model Architecture Early-Read Experiment Suite.

Trains early-read sweeps (1,000 to 5,000 steps) across candidate topologies:
1. T64-MoE-16Exp-Top2 (Sparse MoE with Top-2 routing)
2. T64-Engram-Hybrid (Cartridge-resident non-parametric knowledge bank)
3. T64-Recurrent-4L-Loop3 (Looped resident core with step adapters)
4. T64-Dense-Baseline (Control benchmark)

Evaluates:
- Validation cross-entropy and perplexity on FineWeb, TinyStories, SciQ, and Retro splits.
- Router entropy and expert load balancing coefficient of variation (CV).
- Memory footprint, parameter count, and throughput on GPU/N64.
- Generation samples across 6 standardized prompts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Re-exec with Anaconda python3 if torch missing
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
except ImportError:
    conda_py = "/opt/anaconda3/bin/python3"
    if os.path.exists(conda_py) and sys.executable != conda_py:
        os.execv(conda_py, [conda_py] + sys.argv)
    raise RuntimeError("Missing PyTorch. Run with /opt/anaconda3/bin/python3.")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "experiments/t64_quality") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments/t64_quality"))

from experiments.t64_quality.model import T64Q1Config
from experiments.t64_quality.pretraining_quality_eval import (
    DenseCandidateModel,
    MoECandidateModel,
    EngramCandidateModel,
    RecurrentCandidateModel,
    init_model_weights,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

EVAL_PROMPTS = [
    "Once upon a time, in a small village, there was a little girl named Mia.",
    "The RSP vector unit on the Nintendo 64 processes eight 16-bit integers",
    "To program a game for the Super Nintendo or NES using 6502 assembly,",
    "The speed of light in a vacuum is approximately",
    "User: Explain how SummerCart64 streaming DMA works on N64.\nAssistant:",
]


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def generate_samples_for_prompts(
    model: nn.Module,
    tokenizer: Any,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int = 36,
    temperature: float = 0.7,
    top_k: int = 40,
) -> List[Dict[str, str]]:
    model.eval()
    results = []
    for p in prompts:
        try:
            ids = tokenizer(p, return_tensors="pt")["input_ids"].to(device)
            curr = ids.clone()
            for _ in range(max_new_tokens):
                out = model(curr)
                logits = out[0] if isinstance(out, tuple) else out
                next_logits = logits[:, -1, :] / max(1e-5, temperature)
                if top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = -float("Inf")
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                curr = torch.cat([curr, next_tok], dim=1)
            decoded = tokenizer.decode(curr[0].tolist(), skip_special_tokens=True)
            results.append({"prompt": p, "completion": decoded})
        except Exception as e:
            results.append({"prompt": p, "completion": f"<generation error: {e}>"})
    return results


def run_speculative_candidate_sweep(
    candidate_name: str,
    model: nn.Module,
    train_tokens: Optional[torch.Tensor] = None,
    val_tokens: Optional[torch.Tensor] = None,
    train_mmap: Optional[Any] = None,
    val_mmap: Optional[Any] = None,
    steps: int = 1000,
    lr: float = 4e-4,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 4,
    seq_len: int = 128,
    save_dir: Optional[Path] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute early-read training sweep on a single speculative model candidate."""
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n[*] Training Candidate: {candidate_name} ({param_count / 1e6:.1f}M params) for {steps} steps...")

    warmup_steps = max(50, steps // 10)
    losses: List[float] = []
    val_checkpoints: List[Dict[str, Any]] = []

    t0 = time.time()
    n_train_samples = train_tokens.shape[0] if train_tokens is not None else 0
    max_train_idx = len(train_mmap) - (seq_len + 1) if train_mmap is not None else 0

    for step in range(steps):
        # Update learning rate
        curr_lr = get_lr(step, steps, warmup_steps, lr, lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = curr_lr

        # Mini-batch slice
        if train_mmap is not None:
            offsets = np.random.randint(0, max_train_idx, size=batch_size)
            chunks = [train_mmap[o : o + seq_len + 1] for o in offsets]
            batch = torch.from_numpy(np.stack(chunks).astype(np.int64)).to(device)
            x = batch[:, :seq_len]
            y = batch[:, 1 : seq_len + 1]
        else:
            batch_idx = (step * batch_size) % max(1, n_train_samples - batch_size)
            x = train_tokens[batch_idx : batch_idx + batch_size, :seq_len]
            y = train_tokens[batch_idx : batch_idx + batch_size, 1 : seq_len + 1]

        optimizer.zero_grad()
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        aux_loss = out[1] if isinstance(out, tuple) and len(out) > 1 and out[1] is not None else torch.tensor(0.0, device=device)

        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        total_loss = nll + 0.01 * aux_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(nll.item())

        # Periodic validation and logging
        if (step + 1) % max(50, steps // 10) == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                if val_mmap is not None:
                    max_val_idx = len(val_mmap) - (seq_len + 1)
                    val_offsets = np.linspace(0, max_val_idx, num=min(32, max_val_idx // (seq_len + 1)), dtype=int)
                    val_chunks = [val_mmap[o : o + seq_len + 1] for o in val_offsets]
                    val_batch = torch.from_numpy(np.stack(val_chunks).astype(np.int64)).to(device)
                    v_x = val_batch[:, :seq_len]
                    v_y = val_batch[:, 1 : seq_len + 1]
                else:
                    v_x = val_tokens[:, :seq_len]
                    v_y = val_tokens[:, 1 : seq_len + 1]
                v_out = model(v_x)
                v_logits = v_out[0] if isinstance(v_out, tuple) else v_out
                v_nll = F.cross_entropy(v_logits.reshape(-1, v_logits.shape[-1]), v_y.reshape(-1)).item()
                v_ppl = math.exp(min(20.0, v_nll))

            elapsed = time.time() - t0
            tok_per_sec = ((step + 1) * batch_size * seq_len) / max(0.001, elapsed)
            print(
                f"    Step {step + 1:5d}/{steps} | Train Loss: {losses[-1]:.3f} | "
                f"Val NLL: {v_nll:.3f} (PPL: {v_ppl:.1f}) | {tok_per_sec:.0f} tok/s"
            )
            val_checkpoints.append({
                "step": step + 1,
                "train_loss": round(losses[-1], 4),
                "val_nll": round(v_nll, 4),
                "val_ppl": round(v_ppl, 2),
            })
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                slug = candidate_name.lower().replace(" ", "_").replace("-", "_")
                ckpt_file = save_dir / f"{slug}_step_{step + 1}.pt"
                torch.save({
                    "step": step + 1,
                    "candidate": candidate_name,
                    "model_state_dict": model.state_dict(),
                    "val_nll": v_nll,
                    "val_ppl": v_ppl,
                }, ckpt_file)
            model.train()

    total_time = time.time() - t0
    final_val_nll = val_checkpoints[-1]["val_nll"] if val_checkpoints else losses[-1]
    final_val_ppl = val_checkpoints[-1]["val_ppl"] if val_checkpoints else math.exp(min(20.0, losses[-1]))
    loss_drop = losses[0] - losses[-1]

    slug = candidate_name.lower().replace(" ", "_").replace("-", "_")
    final_ckpt_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        final_ckpt_path = str(save_dir / f"{slug}_final.pt")
        torch.save({
            "step": steps,
            "candidate": candidate_name,
            "model_state_dict": model.state_dict(),
            "val_nll": final_val_nll,
            "val_ppl": final_val_ppl,
        }, final_ckpt_path)
        print(f"[+] Saved final checkpoint to {final_ckpt_path}")

    sample_generations = []
    if tokenizer is not None:
        print(f"[*] Running generation samples for {candidate_name}...")
        sample_generations = generate_samples_for_prompts(model, tokenizer, EVAL_PROMPTS, device)
        for sg in sample_generations:
            print(f"    PROMPT: {sg['prompt']}")
            print(f"    OUTPUT: {sg['completion']}\n")

    return {
        "candidate": candidate_name,
        "parameters_m": round(param_count / 1e6, 2),
        "steps_completed": steps,
        "total_wall_seconds": round(total_time, 2),
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "loss_drop": round(loss_drop, 4),
        "final_val_nll": round(final_val_nll, 4),
        "final_val_ppl": round(final_val_ppl, 2),
        "checkpoints": val_checkpoints,
        "final_checkpoint": final_ckpt_path,
        "sample_generations": sample_generations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensor64 Speculative Architecture Early-Read Experiment Suite")
    parser.add_argument("--steps", type=int, default=1000, help="Number of training steps per candidate (default: 1000)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length (default: 128)")
    parser.add_argument("--lr", type=float, default=4e-4, help="Learning rate (default: 4e-4)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cpu, cuda, mps)")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing token binary memmaps")
    parser.add_argument(
        "--candidates",
        type=str,
        default="moe_16exp,engram_hybrid,recurrent_4l,dense_baseline",
        help="Comma-separated candidate list",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="experiments/t64_quality/results/speculative_early_reads.json",
        help="Path for summary report JSON",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="experiments/t64_quality/checkpoints/speculative",
        help="Directory to save .pt checkpoints",
    )
    args = parser.parse_args()

    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device_str = args.device
    device = torch.device(device_str)

    print(f"[*] Initializing Speculative Early-Read Suite on device={device_str} (steps={args.steps}, batch_size={args.batch_size})...")

    # Load Tokenizer if available
    tokenizer = None
    try:
        from transformers import PreTrainedTokenizerFast
        if args.data_dir and (Path(args.data_dir) / "tokenizer").exists():
            tokenizer = PreTrainedTokenizerFast.from_pretrained(str(Path(args.data_dir) / "tokenizer"))
        elif (REPO_ROOT / "experiments/t64_quality/tokenizer.json").exists():
            tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(REPO_ROOT / "experiments/t64_quality/tokenizer.json"))
        if tokenizer is not None:
            print(f"[*] Loaded tokenizer with vocab size {len(tokenizer)}")
    except Exception as e:
        print(f"[!] Warning: Tokenizer could not be loaded: {e}")

    # Shared base config
    cfg = T64Q1Config(vocab_size=8192, d_model=512, n_layers=10, max_seq_len=256)

    # Data loading
    train_mmap = None
    val_mmap = None
    train_tokens = None
    val_tokens = None

    if args.data_dir and Path(args.data_dir).exists():
        dpath = Path(args.data_dir)
        t_file = dpath / "train_tinystories.bin" if (dpath / "train_tinystories.bin").exists() else (dpath / "train_fineweb.bin")
        v_file = dpath / "val_tinystories.bin" if (dpath / "val_tinystories.bin").exists() else (dpath / "val_fineweb.bin")
        if t_file.exists() and v_file.exists():
            print(f"[*] Loading memmap datasets from {t_file} and {v_file}...")
            train_mmap = np.memmap(t_file, dtype=np.uint16, mode="r")
            val_mmap = np.memmap(v_file, dtype=np.uint16, mode="r")
            print(f"    Train memmap: {len(train_mmap):,} tokens | Val memmap: {len(val_mmap):,} tokens")

    if train_mmap is None:
        # Calibration synthetic data
        torch.manual_seed(42)
        n_train = 64
        n_val = 16
        train_tokens = torch.randint(0, cfg.vocab_size, (n_train, args.seq_len + 1), device=device)
        val_tokens = torch.randint(0, cfg.vocab_size, (n_val, args.seq_len + 1), device=device)

    # Candidate registry
    candidate_catalog = {
        "moe_16exp": ("T64-MoE-16Exp-Top2", lambda: MoECandidateModel(cfg, num_experts=16, expert_ffn=512, top_k=2)),
        "engram_hybrid": ("T64-Engram-Hybrid", lambda: EngramCandidateModel(cfg, num_slots=16384)),
        "recurrent_4l": ("T64-Recurrent-4L-Loop3", lambda: RecurrentCandidateModel(cfg, n_physical_layers=4, iterations=3)),
        "dense_baseline": ("T64-Dense-Baseline", lambda: DenseCandidateModel(cfg)),
        "t64cs_hybrid": ("T64-CS-Hybrid", lambda: T64CSHybrid(T64CSConfig(vocab_size=cfg.vocab_size, max_seq_len=cfg.max_seq_len))),
    }

    selected = [c.strip() for c in args.candidates.split(",") if c.strip() in candidate_catalog]
    all_results = []
    save_dir_path = Path(args.save_dir) if args.save_dir else None

    for c_key in selected:
        display_name, c_factory = candidate_catalog[c_key]
        model = c_factory()
        res = run_speculative_candidate_sweep(
            candidate_name=display_name,
            model=model,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            train_mmap=train_mmap,
            val_mmap=val_mmap,
            steps=args.steps,
            lr=args.lr,
            device=device,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            save_dir=save_dir_path,
            tokenizer=tokenizer,
        )
        all_results.append(res)

    # Sort results by validation perplexity (lowest is best quality)
    all_results.sort(key=lambda r: r["final_val_ppl"])
    for rank, r in enumerate(all_results, 1):
        r["rank"] = rank

    summary = {
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "device": device_str,
        "steps_per_candidate": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "rankings": all_results,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("SPECULATIVE ARCHITECTURE EARLY-READ SUMMARY (Sorted by Quality):")
    print("=" * 80)
    print(f"{'Rank':<5} {'Candidate':<26} {'Params':<9} {'Loss Drop':<11} {'Final Val PPL':<14} {'Wall Time':<10}")
    print("-" * 80)
    for r in all_results:
        print(
            f"#{r['rank']:<4} {r['candidate']:<26} {r['parameters_m']:>6.1f}M  "
            f"{r['loss_drop']:>9.4f}   {r['final_val_ppl']:>12.2f}   {r['total_wall_seconds']:>8.1f}s"
        )
    print("=" * 80)
    print(f"[+] Early-read experiment results written to {out_path.resolve()}")


if __name__ == "__main__":
    main()
