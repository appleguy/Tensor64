"""Training script for T64-Q1 with QAT and collapse prevention checks.

Handles:
- BF16 autocast training with AdamW and cosine schedule with warmup.
- Pilot run (~20 min) measuring tokens/s, loss descent, and collapse checks.
- Main run sized to finish in <=11 hours wall clock.
- Collapse checks:
  * Val NLL per source (FineWeb-Edu, TinyStories, Instruct)
  * Val NLL with simulated N64 INT8 KV cache + INT16 activation rounding
  * Top-1 unique predicted tokens over 4096 positions (collapse detection)
  * Greedy & sampled (T=0.8, top-p 0.9) generations for 6 fixed prompts
- QAT: INT4 symmetric tile fake-quantization for final ~25% of steps.
- Checkpointing every ~30 min (resumable).
- JSON progress log and small status polling script.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from model import T64Q1Config, T64Q1LMHeadModel, count_parameters
from tokenizer_data import MixedMemmapDataset, SingleMemmapValDataset

FIXED_PROMPTS = [
    # 3 story prompts
    "Once upon a time, in a small village, there was a little",
    "Lily and Tim were playing in the garden when suddenly",
    "A brave little mouse decided to explore the dark",
    # 2 factual prompts
    "The Earth orbits around the Sun because",
    "Computers process information by using",
    # 1 instruction prompt
    "User: How can I build a wooden toy box?\nAssistant:",
]


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step > total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_val_nll(
    model: T64Q1LMHeadModel,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 40,
    simulate_n64: bool = False,
) -> float:
    """Evaluate NLL (cross entropy loss) on a validation dataset."""
    model.eval()
    orig_sim = model.simulate_n64
    model.enable_simulate_n64(simulate_n64)

    total_loss = 0.0
    total_tokens = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, labels=y)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    model.enable_simulate_n64(orig_sim)
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def check_top1_diversity(
    model: T64Q1LMHeadModel,
    val_loader: DataLoader,
    device: torch.device,
    target_positions: int = 4096,
) -> int:
    """Check unique predicted top-1 tokens over target_positions tokens."""
    model.eval()
    collected_preds = []
    total_pos = 0

    for x, _ in val_loader:
        x = x.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, _ = model(x)
        preds = torch.argmax(logits, dim=-1).view(-1)
        collected_preds.append(preds.cpu())
        total_pos += preds.numel()
        if total_pos >= target_positions:
            break

    all_preds = torch.cat(collected_preds)[:target_positions]
    unique_count = len(torch.unique(all_preds))
    return unique_count


@torch.no_grad()
def run_fixed_prompt_generations(
    model: T64Q1LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    device: torch.device,
    max_new_tokens: int = 36,
) -> List[Dict[str, str]]:
    """Run greedy and sampled generations for the 6 fixed prompts."""
    model.eval()
    results = []

    for prompt in FIXED_PROMPTS:
        enc = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        # Greedy
        greedy_ids = model.generate(
            enc,
            max_new_tokens=max_new_tokens,
            sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
        greedy_text = tokenizer.decode(greedy_ids[0].tolist(), skip_special_tokens=True)

        # Sampled (T=0.8, top_p=0.9)
        sampled_ids = model.generate(
            enc,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
            sample=True,
            eos_token_id=tokenizer.eos_token_id,
        )
        sampled_text = tokenizer.decode(sampled_ids[0].tolist(), skip_special_tokens=True)

        results.append({
            "prompt": prompt,
            "greedy": greedy_text,
            "sampled": sampled_text,
        })
    return results


def train_loop(
    model: T64Q1LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    train_dataset: MixedMemmapDataset,
    val_loaders: Dict[str, DataLoader],
    args: argparse.Namespace,
    device: torch.device,
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True if device.type == "cuda" else False,
    )

    checkpoint_path = args.checkpoints_dir / "checkpoint_latest.pt"
    start_step = 0
    tokens_seen = 0
    t0_global = time.time()

    # Resume if requested/available
    if checkpoint_path.exists() and not args.fresh:
        print(f"Loading checkpoint from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        tokens_seen = ckpt.get("tokens_seen", 0)
        print(f"Resumed from step {start_step:,} ({tokens_seen:,} tokens seen).")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
    )
    train_iter = iter(train_loader)

    total_steps = args.max_steps
    qat_start_step = int(total_steps * (1.0 - args.qat_ratio))
    print(f"Training for {total_steps:,} total steps (QAT begins at step {qat_start_step:,}).")

    last_save_time = time.time()
    step_times = []
    progress_log_path = args.checkpoints_dir / "progress.json"

    model.train()
    running_loss = 0.0
    accum_steps = args.gradient_accumulation_steps

    for step in range(start_step + 1, total_steps + 1):
        t_step_start = time.time()

        # Update QAT status
        is_qat = step >= qat_start_step
        model.enable_qat(is_qat)

        # LR schedule
        lr = get_lr(step, total_steps, args.warmup_steps, args.learning_rate, args.min_lr)
        if is_qat:
            lr *= 0.6  # slightly lower LR for QAT fine-tuning
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        for _ in range(accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            tokens_in_batch = x.numel()
            tokens_seen += tokens_in_batch

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(x, labels=y)
                loss = loss / accum_steps

            loss.backward()
            running_loss += loss.item() * accum_steps

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        dt = time.time() - t_step_start
        step_times.append(dt)
        if len(step_times) > 50:
            step_times.pop(0)

        # Log training step
        if step % args.log_interval == 0:
            avg_step_time = sum(step_times) / len(step_times)
            tokens_per_sec = (args.batch_size * accum_steps * args.seq_len) / max(avg_step_time, 1e-5)
            step_loss = running_loss / args.log_interval
            running_loss = 0.0
            eta_s = (total_steps - step) * avg_step_time
            print(
                f"Step {step:6d}/{total_steps} | "
                f"Loss: {step_loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"QAT: {'ON' if is_qat else 'OFF'} | "
                f"{tokens_per_sec:,.0f} tok/s | "
                f"ETA: {eta_s / 3600:.2f}h"
            )

        # Full Evaluation & Collapse Check
        if step % args.eval_interval == 0 or step == total_steps or step == 10:
            print(f"\n--- RUNNING EVALUATION AT STEP {step:,} (QAT={is_qat}) ---")
            val_fw = evaluate_val_nll(model, val_loaders["fineweb"], device)
            val_ts = evaluate_val_nll(model, val_loaders["tinystories"], device)
            val_ins = evaluate_val_nll(model, val_loaders["instruct"], device)

            # Simulated N64 INT8 KV + INT16 act rounding
            val_sim = evaluate_val_nll(model, val_loaders["tinystories"], device, simulate_n64=True)

            # Top-1 unique tokens over 4096 positions
            unique_top1 = check_top1_diversity(model, val_loaders["tinystories"], device, target_positions=4096)

            print(f"  Val NLL -> FineWeb: {val_fw:.4f} | TinyStories: {val_ts:.4f} | Instruct: {val_ins:.4f}")
            print(f"  Simulated N64 Val NLL (INT8 KV + INT16 act): {val_sim:.4f}")
            print(f"  Top-1 unique predicted tokens over 4096 pos: {unique_top1} / 4096")

            # Warning if diversity is collapsed
            if unique_top1 < 50:
                print(f"  [WARNING] Token diversity severely collapsed ({unique_top1} unique tokens)!")
            else:
                print(f"  [PASS] Token diversity healthy.")

            # Sample generations
            gen_samples = run_fixed_prompt_generations(model, tokenizer, device)
            print(f"\n  Sample Generation 1 (Story):")
            print(f"    Prompt: {gen_samples[0]['prompt']}")
            print(f"    Greedy: {gen_samples[0]['greedy']}")
            print(f"    Sampled: {gen_samples[0]['sampled']}")

            print(f"  Sample Generation 6 (Instruction):")
            print(f"    Prompt: {gen_samples[5]['prompt']}")
            print(f"    Greedy: {gen_samples[5]['greedy']}")
            print(f"    Sampled: {gen_samples[5]['sampled']}\n")

            # Update progress log JSON
            avg_step_time = sum(step_times) / max(len(step_times), 1)
            tokens_per_sec = (args.batch_size * accum_steps * args.seq_len) / max(avg_step_time, 1e-5)
            progress_data = {
                "step": step,
                "total_steps": total_steps,
                "percent_complete": round((step / total_steps) * 100, 2),
                "is_qat": is_qat,
                "tokens_seen": tokens_seen,
                "tokens_per_sec": round(tokens_per_sec, 1),
                "step_loss": round(step_loss if step % args.log_interval == 0 else 0.0, 4),
                "val_nll_fineweb": round(val_fw, 4),
                "val_nll_tinystories": round(val_ts, 4),
                "val_nll_instruct": round(val_ins, 4),
                "val_nll_simulated_n64": round(val_sim, 4),
                "unique_top1_4096": unique_top1,
                "sample_generation": gen_samples[0]["sampled"],
                "elapsed_hours": round((time.time() - t0_global) / 3600, 2),
                "eta_hours": round(((total_steps - step) * avg_step_time) / 3600, 2),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(progress_log_path, "w", encoding="utf-8") as f:
                json.dump(progress_data, f, indent=2)

            model.train()

        # Checkpoint every 30 minutes or at finish
        now = time.time()
        if (now - last_save_time >= 1800) or (step == total_steps):
            print(f"Saving checkpoint to {checkpoint_path}...")
            torch.save(
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": model.config,
                },
                checkpoint_path,
            )
            last_save_time = now

    print(f"\nTraining completed! Total tokens seen: {tokens_seen:,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/t64q1"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints/t64q1"))
    parser.add_argument("--pilot", action="store_true", help="Run 20-min pilot run")
    parser.add_argument("--fresh", action="store_true", help="Start fresh training without resuming")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--qat-ratio", type=float, default=0.25)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=1000)
    args = parser.parse_args()

    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    tok_dir = args.data_dir / "tokenizer"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    print(f"Loaded tokenizer with vocab size {len(tokenizer)}")

    # Model
    cfg = T64Q1Config(vocab_size=len(tokenizer), max_seq_len=args.seq_len)
    model = T64Q1LMHeadModel(cfg).to(device)
    count_parameters(model)

    # Datasets
    train_dataset = MixedMemmapDataset(args.data_dir, seq_len=args.seq_len)
    val_loaders = {
        "fineweb": DataLoader(SingleMemmapValDataset(args.data_dir / "val_fineweb.bin", seq_len=args.seq_len), batch_size=8),
        "tinystories": DataLoader(SingleMemmapValDataset(args.data_dir / "val_tinystories.bin", seq_len=args.seq_len), batch_size=8),
        "instruct": DataLoader(SingleMemmapValDataset(args.data_dir / "val_instruct.bin", seq_len=args.seq_len), batch_size=8),
    }

    if args.pilot:
        print("\n=== RUNNING PILOT MODE (~20 MINUTES) ===")
        # Pilot: ~3,000 steps at batch 64 * 512 = ~98M tokens, taking ~15-20 min
        args.max_steps = 3000
        args.eval_interval = 500
        args.warmup_steps = 150
        args.qat_ratio = 0.25

    train_loop(model, tokenizer, train_dataset, val_loaders, args, device)


if __name__ == "__main__":
    main()
