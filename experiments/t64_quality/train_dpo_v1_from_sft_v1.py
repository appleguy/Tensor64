#!/usr/bin/env python3
"""Train the Tensor64 CS Hybrid preference policy with standard summed-token DPO."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch

from experiments.t64_quality.dpo_utils_v1 import dpo_loss, pair_ids, read_jsonl, sha256, sequence_logps
from experiments.t64_quality.eval_english_facts_checkpoint_v2 import locked_tokenizer
from experiments.t64_quality.t64cs_hybrid import bf16_autocast, build_model
from experiments.t64_quality.train_t64cs import atomic_save, param_groups

SCHEMA = "t64-dpo-from-sft-v1"


def _base_receipt_sha(receipt: dict) -> str | None:
    return receipt.get("checkpoint_sha256") or receipt.get("final_checkpoint_sha256")


def _batch_inputs(rows: list[dict], tokenizer, device: torch.device, max_new: int, max_context: int):
    encoded = []
    for row in rows:
        ids = pair_ids(tokenizer, row["prompt"], row["chosen"], row["rejected"], max_new)
        for response_key in ("chosen_ids", "rejected_ids"):
            seq = ids["prompt_ids"] + ids[response_key]
            if len(seq) > max_context:
                raise ValueError("pair_over_context")
            encoded.append((seq, len(ids["prompt_ids"])))
    pad_id = tokenizer.token_to_id("<|pad|>")
    width = max(len(ids) for ids, _ in encoded)
    token_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long, device=device)
    lengths, prompts = [], []
    for index, (ids, prompt_len) in enumerate(encoded):
        token_ids[index, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        lengths.append(len(ids))
        prompts.append(prompt_len)
    return token_ids, lengths, prompts


def _logps(model, rows: list[dict], tokenizer, device, max_new: int, max_context: int, grad: bool):
    ids, lengths, prompt_lengths = _batch_inputs(rows, tokenizer, device, max_new, max_context)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, bf16_autocast(device):
        output = model(ids)
        logits = output[0] if isinstance(output, tuple) else output
        values = sequence_logps(logits, ids, lengths, prompt_lengths)
    counts = torch.tensor([n - p for n, p in zip(lengths, prompt_lengths)], dtype=torch.float32, device=device)
    return values, counts


def _payload(model, args, step: int, steps: int, base_sha: str, pairs_sha: str, bits: int):
    return {
        "step": step, "steps": steps, "arch": "t64cs_hybrid", "arch_config": model.cfg.__dict__,
        "model_state_dict": model.state_dict(), "qat_enabled": True, "qat_bits": bits,
        "base_checkpoint_sha256": base_sha, "dpo_pairs_sha256": pairs_sha,
        "dpo_schema": SCHEMA, "beta": args.beta, "lr": args.lr, "epochs": args.epochs, "sft_alpha": args.sft_alpha,
    }


def train(args, device: torch.device) -> dict:
    if not args.base_checkpoint.is_file() or args.base_checkpoint.is_symlink():
        raise FileNotFoundError("SFT base checkpoint missing or symlinked")
    base_sha = sha256(args.base_checkpoint)
    if base_sha != args.base_sha256.lower():
        raise RuntimeError("SFT base checkpoint SHA mismatch")
    base_receipt = json.loads(args.base_receipt.read_text(encoding="utf-8"))
    if _base_receipt_sha(base_receipt) != base_sha:
        raise RuntimeError("SFT base checkpoint does not match its receipt")
    pairs_sha = sha256(args.pairs)
    if pairs_sha != args.pairs_sha256.lower():
        raise RuntimeError("DPO pairs SHA mismatch")
    rows = read_jsonl(args.pairs)
    if not rows:
        raise ValueError("DPO pair file is empty")
    tokenizer = locked_tokenizer(args.tokenizer)
    ck = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
    if ck.get("arch") != "t64cs_hybrid" or not isinstance(ck.get("arch_config"), dict):
        raise RuntimeError("SFT base is not a Tensor64 CS Hybrid checkpoint")
    bits = int(ck.get("qat_bits", 4))
    if ck.get("qat_enabled") is not True or (args.qat_bits is not None and bits != args.qat_bits):
        raise RuntimeError("SFT base must have matching completed QAT")
    if bits not in (3, 4):
        raise ValueError("qat-bits must be 3 or 4")
    args.qat_bits = bits
    # Validate every row before allocating models or starting optimization.
    max_context = int(ck["arch_config"].get("max_seq_len", 512))
    for row in rows:
        for key in ("prompt", "chosen", "rejected"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"pair row is missing text field {key}")
        ids = pair_ids(tokenizer, row["prompt"], row["chosen"], row["rejected"], args.max_new)
        if max(len(ids["prompt_ids"]) + len(ids["chosen_ids"]),
               len(ids["prompt_ids"]) + len(ids["rejected_ids"])) > max_context:
            raise ValueError("pair_over_context")
    sample_count = max(1, min(len(rows), math.ceil(len(rows) * args.epochs)))
    order = list(range(len(rows)))
    rng = random.Random(args.seed)
    rng.shuffle(order)
    order = order[:sample_count]
    total_steps = math.ceil(sample_count / args.batch_size)
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("max-steps must be positive")
        total_steps = min(total_steps, args.max_steps)
        order = order[:total_steps * args.batch_size]
    if total_steps < 1:
        raise ValueError("training schedule has zero steps")
    save: Path = args.save_dir
    save.mkdir(parents=True, exist_ok=True)
    if any(save.iterdir()):
        raise FileExistsError("refusing DPO training into a nonempty output directory")

    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(args.qat_bits)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_model(ck["arch_config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(True)
    model.to(device)
    reference = copy.deepcopy(model)
    for param in reference.parameters():
        param.requires_grad_(False)
    model.train()
    reference.eval()  # frozen reference: deterministic depth, no MoE capacity drops
    del ck
    optimizer = torch.optim.AdamW(
        param_groups(model, 0.01, 1.0), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        fused=device.type == "cuda",
    )
    checkpoint_steps = sorted({max(1, min(total_steps, math.ceil(total_steps * frac)))
                               for frac in (args.ckpt_every_frac, 2 * args.ckpt_every_frac,
                                            3 * args.ckpt_every_frac, 4 * args.ckpt_every_frac)
                               if frac < 1.0})
    log_path = save / "progress.jsonl"
    start = time.monotonic()
    final_metrics = {}
    with log_path.open("x", encoding="utf-8") as log_file:
        for step in range(total_steps):
            batch_ids = order[step * args.batch_size:(step + 1) * args.batch_size]
            batch = [rows[index] for index in batch_ids]
            lr = args.lr if args.warmup <= 0 else args.lr * min(1.0, (step + 1) / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            policy_logp, counts = _logps(model, batch, tokenizer, device, args.max_new, max_context, True)
            with torch.no_grad():
                ref_logp, _ = _logps(reference, batch, tokenizer, device, args.max_new, max_context, False)
            policy_pair = policy_logp.view(len(batch), 2)
            ref_pair = ref_logp.view(len(batch), 2)
            metrics = dpo_loss(policy_pair[:, 0], policy_pair[:, 1], ref_pair[:, 0], ref_pair[:, 1], args.beta)
            # RPO (Pang et al. 2024): length-normalized NLL on the chosen response keeps its likelihood from collapsing.
            chosen_nll = -(policy_pair[:, 0] / counts.view(len(batch), 2)[:, 0]).mean()
            metrics["chosen_nll_per_token"] = chosen_nll.detach()
            total = metrics["loss"] + args.sft_alpha * chosen_nll if args.sft_alpha > 0 else metrics["loss"]
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_metrics = {key: float(value.detach().cpu()) for key, value in metrics.items()}
            done = step + 1
            if done % args.log_every == 0 or done == total_steps:
                rec = {"step": done, "steps": total_steps, "lr": lr, "grad_norm": float(grad_norm),
                       "elapsed_s": round(time.monotonic() - start, 2), **final_metrics}
                log_file.write(json.dumps(rec, sort_keys=True) + "\n")
                log_file.flush()
                print(json.dumps(rec, sort_keys=True), flush=True)
            if done in checkpoint_steps:
                atomic_save(_payload(model, args, done, total_steps, base_sha, pairs_sha, bits),
                            save / f"ckpt_step_{done}.pt")
        final = save / "final.pt"
        atomic_save(_payload(model, args, total_steps, total_steps, base_sha, pairs_sha, bits), final)
    receipt = {
        "schema": SCHEMA, "checkpoint_sha256": sha256(final), "path": str(final),
        "base_checkpoint_sha256": base_sha, "pairs_sha256": pairs_sha,
        "pairs": len(rows), "epochs": args.epochs, "examples_seen": len(order),
        "steps": total_steps, "beta": args.beta, "lr": args.lr, "warmup": args.warmup, "sft_alpha": args.sft_alpha,
        "qat_on_throughout": True, "qat_bits": bits,
        "final_metrics": final_metrics, "created_unix": time.time(),
    }
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (save / "dpo_receipt.json").write_text(receipt_text, encoding="utf-8")
    (save / "receipt.json").write_text(receipt_text, encoding="utf-8")
    return receipt


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--base-sha256", required=True)
    ap.add_argument("--base-receipt", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--pairs-sha256", required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=REPO / "experiments/t64_quality/tokenizer.json")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--sft-alpha", type=float, default=0.0, help="RPO weight on chosen NLL per token (0 = pure DPO)")
    ap.add_argument("--ckpt-every-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--max-steps", type=int, help="optional bounded smoke limit")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--qat-bits", type=int)
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    args = ap.parse_args(argv)
    if not 0 < args.epochs <= 1.0:
        ap.error("--epochs must be in (0, 1]")
    if not 0 < args.ckpt_every_frac <= 0.5 or args.batch_size < 1 or args.warmup < 0 or args.log_every < 1:
        ap.error("invalid batch, warmup, logging, or checkpoint fraction")
    if args.sft_alpha < 0:
        ap.error("--sft-alpha must be >= 0")
    if not 0 < args.beta or not 0 < args.lr or not 1 <= args.max_new <= 96:
        ap.error("beta/lr must be positive and max-new must be in 1..96")
    return args


def main(argv=None):
    args = parse(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    receipt = train(args, torch.device(args.device))
    print("DPO_COMPLETE", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
