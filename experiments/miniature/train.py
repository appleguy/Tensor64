#!/usr/bin/env python3
"""Train a deterministic matched-miniature LM on native Apple MLX."""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import tokenizers
from mlx.utils import tree_flatten

from model import MiniatureLM, model_config, parameter_count, state_bytes


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_data(data_dir: Path, vocab: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    prefix = data_dir / f"wikitext103-{split}-{vocab}"
    return (
        np.load(prefix.with_suffix(".ids.npy"), mmap_mode="r", allow_pickle=False),
        np.load(prefix.with_suffix(".byte_lengths.npy"), mmap_mode="r", allow_pickle=False),
    )


def load_or_make_schedule(
    path: Path,
    token_count: int,
    steps: int,
    batch_size: int,
    context: int,
    seed: int,
) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (steps, batch_size)
    if path.exists():
        starts = np.load(path, mmap_mode="r", allow_pickle=False)
        if starts.shape != shape:
            raise ValueError(f"existing schedule shape {starts.shape} does not match {shape}")
        if int(starts.max()) + context >= token_count:
            raise ValueError("existing schedule indexes beyond the current training split")
        return starts
    rng = np.random.Generator(np.random.PCG64(seed))
    starts = rng.integers(
        0,
        token_count - context,
        size=shape,
        dtype=np.int64,
    )
    np.save(path, starts, allow_pickle=False)
    return starts


def batch_from_starts(tokens: np.ndarray, starts: np.ndarray, context: int) -> tuple[mx.array, mx.array]:
    rows = np.stack([tokens[int(start) : int(start) + context + 1] for start in starts])
    rows = np.asarray(rows, dtype=np.int32)
    return mx.array(rows[:, :-1]), mx.array(rows[:, 1:])


def evaluate(
    model: MiniatureLM,
    tokens: np.ndarray,
    token_bytes: np.ndarray,
    context: int,
    stride: int,
    batch_windows: int,
) -> dict[str, float | int]:
    """Score every next-token target once with a 128-token sliding context."""
    if stride <= 0 or context <= stride:
        raise ValueError("evaluation requires 0 < stride < context")
    last_target = len(tokens) - 1
    if last_target < 1:
        raise ValueError("evaluation split needs at least two tokens")
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    nll = 0.0
    targets = 0
    utf8_bytes = 0
    target_start = 1
    while target_start <= last_target:
        target_count = min(stride, last_target - target_start + 1)
        input_start = max(0, target_start - stride - 1)
        input_ids = np.zeros(context, dtype=np.int32)
        available = min(context, len(tokens) - input_start)
        input_ids[:available] = tokens[input_start : input_start + available]
        labels = np.zeros(context, dtype=np.int32)
        byte_labels = np.zeros(context, dtype=np.int64)
        mask = np.zeros(context, dtype=np.float32)
        output_offset = target_start - (input_start + 1)
        labels[output_offset : output_offset + target_count] = tokens[
            target_start : target_start + target_count
        ]
        byte_labels[output_offset : output_offset + target_count] = token_bytes[
            target_start : target_start + target_count
        ]
        mask[output_offset : output_offset + target_count] = 1.0
        windows.append((input_ids, labels, byte_labels, mask))
        target_start += stride

    for offset in range(0, len(windows), batch_windows):
        batch = windows[offset : offset + batch_windows]
        inputs = mx.array(np.stack([row[0] for row in batch]))
        labels = mx.array(np.stack([row[1] for row in batch]))
        masks = mx.array(np.stack([row[3] for row in batch]))
        logits = model(inputs)
        losses = nn.losses.cross_entropy(logits, labels, reduction="none")
        nll += float(mx.sum(losses * masks).item())
        targets += int(sum(row[3].sum() for row in batch))
        utf8_bytes += int(sum(row[2].sum() for row in batch))
    return {
        "negative_log_likelihood_nats": nll,
        "tokens": targets,
        "utf8_bytes": utf8_bytes,
        "loss_nats_per_token": nll / targets,
        "perplexity": math.exp(min(nll / targets, 80.0)),
        "bits_per_utf8_byte": nll / math.log(2.0) / utf8_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("dense_gqa", "shortconv_periodic_gqa"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4883)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batch-windows", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    if args.context != 128:
        raise ValueError("the current matched miniature architecture is fixed at context 128")
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch size must be positive")

    data_dir = args.data_dir.expanduser().resolve()
    consumed_tokens = args.steps * args.batch_size * args.context
    output_root = args.output_dir.expanduser().resolve()
    output_dir = (
        output_root
        / args.variant
        / f"seed-{args.seed:04d}"
        / f"tokens-{consumed_tokens}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "summary.json").exists():
        raise FileExistsError(f"completed output already exists: {output_dir}")
    data_manifest_path = data_dir / f"wikitext103-manifest-{args.vocab_size}.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest["vocab_size"] != args.vocab_size:
        raise ValueError("data manifest vocab size differs from the requested model")
    train_tokens, _ = get_data(data_dir, args.vocab_size, "train")
    valid_tokens, valid_bytes = get_data(data_dir, args.vocab_size, "valid")
    test_tokens, test_bytes = get_data(data_dir, args.vocab_size, "test")

    schedule_name = (
        f"bpe-{data_manifest['tokenizer_sha256'][:10]}-seed-{args.seed:04d}"
        f"-steps-{args.steps}-batch-{args.batch_size}-ctx-{args.context}.npy"
    )
    schedule_path = output_root / "schedules" / schedule_name
    starts = load_or_make_schedule(
        schedule_path,
        len(train_tokens),
        args.steps,
        args.batch_size,
        args.context,
        args.seed,
    )
    schedule_sha256 = file_sha256(schedule_path)

    mx.random.seed(args.seed)
    cfg = model_config(args.variant, args.vocab_size, args.context)
    model = MiniatureLM(cfg)
    mx.eval(model.parameters())
    params = parameter_count(model)
    optimizer = optim.AdamW(
        learning_rate=args.learning_rate,
        weight_decay=0.1,
    )

    def loss_fn(model: MiniatureLM, batch: tuple[mx.array, mx.array]) -> mx.array:
        input_ids, labels = batch
        return nn.losses.cross_entropy(model(input_ids), labels, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(input_ids: mx.array, labels: mx.array) -> mx.array:
        loss, grads = loss_and_grad(model, (input_ids, labels))
        optimizer.update(model, grads)
        return loss

    run_config = {
        "variant": args.variant,
        "model": cfg.as_dict(),
        "parameter_count": params,
        "state_bytes_at_fp16": state_bytes(cfg, args.context, 2),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "context": args.context,
        "training_tokens": consumed_tokens,
        "learning_rate_peak": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "weight_decay": 0.1,
        "data_manifest_sha256": file_sha256(data_manifest_path),
        "tokenizer_sha256": data_manifest["tokenizer_sha256"],
        "batch_schedule_sha256": schedule_sha256,
        "batch_schedule": str(schedule_path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mlx": mx.__version__,
        "tokenizers": tokenizers.__version__,
        "device": str(mx.default_device()),
    }
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    history_path = output_dir / "history.jsonl"

    def record(step: int, evaluation: dict) -> None:
        item = {"step": step, "training_tokens_seen": step * args.batch_size * args.context}
        item.update(evaluation)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, sort_keys=True) + "\n")
        print(json.dumps(item, sort_keys=True), flush=True)

    initial_eval = evaluate(
        model,
        valid_tokens,
        valid_bytes,
        args.context,
        args.context // 2,
        args.eval_batch_windows,
    )
    record(0, {"split": "valid", **initial_eval})

    tic = time.perf_counter()
    for step in range(args.steps):
        lr_scale = min(1.0, (step + 1) / max(args.warmup_steps, 1))
        progress = step / max(args.steps - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.learning_rate = args.learning_rate * lr_scale * cosine
        input_ids, labels = batch_from_starts(
            train_tokens,
            starts[step],
            args.context,
        )
        loss = train_step(input_ids, labels)
        mx.eval(state, loss)
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            elapsed = time.perf_counter() - tic
            print(
                f"step={step + 1}/{args.steps} "
                f"tokens={(step + 1) * args.batch_size * args.context} "
                f"train_loss={float(loss.item()):.5f} "
                f"steps_per_second={(step + 1) / elapsed:.3f}",
                flush=True,
            )
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            metrics = evaluate(
                model,
                valid_tokens,
                valid_bytes,
                args.context,
                args.context // 2,
                args.eval_batch_windows,
            )
            record(step + 1, {"split": "valid", **metrics})

    test_metrics = evaluate(
        model,
        test_tokens,
        test_bytes,
        args.context,
        args.context // 2,
        args.eval_batch_windows,
    )
    record(args.steps, {"split": "test", **test_metrics})
    weights_path = output_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), dict(tree_flatten(model.parameters())))
    run_config["checkpoint"] = str(weights_path)
    run_config["checkpoint_sha256"] = file_sha256(weights_path)
    (output_dir / "summary.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(json.dumps(run_config, indent=2), flush=True)


if __name__ == "__main__":
    main()
