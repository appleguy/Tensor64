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
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import tokenizers
from mlx.utils import tree_flatten

import model as model_module
from model import MiniatureLM, model_config, parameter_count, state_bytes
from generate_samples import DEFAULT_PROMPTS, generate_continuation


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_data(
    data_dir: Path, vocab: int, split: str, manifest: dict
) -> tuple[np.ndarray, np.ndarray]:
    record = manifest["splits"][split]
    ids_path = data_dir / record["ids_file"]
    bytes_path = data_dir / record["byte_lengths_file"]
    if file_sha256(ids_path) != record["ids_sha256"]:
        raise ValueError(f"{split} token-array hash differs from the data manifest")
    if file_sha256(bytes_path) != record["byte_lengths_sha256"]:
        raise ValueError(f"{split} byte-array hash differs from the data manifest")
    tokens = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    token_bytes = np.load(bytes_path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or token_bytes.shape != tokens.shape:
        raise ValueError(f"{split} token IDs and byte lengths have incompatible shapes")
    if tokens.size == 0 or int(tokens.max()) >= vocab:
        raise ValueError(f"{split} token IDs are empty or outside vocabulary size {vocab}")
    if int(token_bytes.min()) < 1:
        raise ValueError(f"{split} contains a non-positive token byte length")
    if int(token_bytes.sum()) != record["token_utf8_bytes"]:
        raise ValueError(f"{split} token byte total differs from the data manifest")
    return tokens, token_bytes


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
        if np.any(starts < 0):
            raise ValueError("existing schedule contains negative token offsets")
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
    batch_windows: int,
    max_targets: int | None = None,
) -> dict[str, float | int]:
    """Score each next-token target once in fixed-size, non-overlapping blocks."""
    last_target = len(tokens) - 1
    if last_target < 1:
        raise ValueError("evaluation split needs at least two tokens")
    if max_targets is not None:
        if max_targets < 1:
            raise ValueError("evaluation target budget must be positive")
        last_target = min(last_target, max_targets)
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    nll = 0.0
    targets = 0
    utf8_bytes = 0
    def score_batch(batch):
        nonlocal nll, targets, utf8_bytes
        inputs = mx.array(np.stack([row[0] for row in batch]))
        labels = mx.array(np.stack([row[1] for row in batch]))
        masks = mx.array(np.stack([row[3] for row in batch]))
        logits = model(inputs)
        losses = nn.losses.cross_entropy(logits, labels, reduction="none")
        nll += float(mx.sum(losses * masks).item())
        targets += int(sum(row[3].sum() for row in batch))
        utf8_bytes += int(sum(row[2].sum() for row in batch))

    target_start = 1
    while target_start <= last_target:
        target_count = min(context, last_target - target_start + 1)
        input_start = target_start - 1
        input_ids = np.zeros(context, dtype=np.int32)
        input_ids[:target_count] = tokens[input_start : input_start + target_count]
        labels = np.zeros(context, dtype=np.int32)
        byte_labels = np.zeros(context, dtype=np.int64)
        mask = np.zeros(context, dtype=np.float32)
        labels[:target_count] = tokens[target_start : target_start + target_count]
        byte_labels[:target_count] = token_bytes[target_start : target_start + target_count]
        mask[:target_count] = 1.0
        windows.append((input_ids, labels, byte_labels, mask))
        if len(windows) == batch_windows:
            score_batch(windows)
            windows.clear()
        target_start += context
    if windows:
        score_batch(windows)
    mean_nll = nll / targets
    return {
        "negative_log_likelihood_nats": nll,
        "tokens": targets,
        "utf8_bytes": utf8_bytes,
        "loss_nats_per_token": mean_nll,
        "perplexity": math.exp(mean_nll),
        "bits_per_utf8_byte": nll / math.log(2.0) / utf8_bytes,
        "evaluation_context_policy": "non-overlapping target blocks; each input block has up to context preceding tokens",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--variant", choices=("dense_gqa", "shortconv_periodic_gqa"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4883)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batch-windows", type=int, default=16)
    parser.add_argument(
        "--eval-max-targets",
        type=int,
        help="deterministically score only the first N validation/test targets",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1000,
        help="generate fixed-prompt continuations every N steps; use 0 to disable",
    )
    parser.add_argument("--sample-max-new-tokens", type=int, default=100)
    parser.add_argument("--sample-temperature", type=float, default=0.8)
    parser.add_argument("--sample-top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=6400)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="evaluate test after training; reserve this for frozen full runs",
    )
    args = parser.parse_args()
    if args.context != 128:
        raise ValueError("the current matched miniature architecture is fixed at context 128")
    if args.steps < 1 or args.batch_size < 1 or args.warmup_steps < 1:
        raise ValueError("steps, batch size, and warmup steps must be positive")
    if args.eval_every < 1 or args.eval_batch_windows < 1:
        raise ValueError("evaluation cadence and evaluation batch size must be positive")
    if args.eval_max_targets is not None and args.eval_max_targets < 1:
        raise ValueError("evaluation target budget must be positive")
    if args.sample_every < 0 or args.sample_max_new_tokens < 1:
        raise ValueError("sample cadence cannot be negative and sample length must be positive")
    if args.sample_temperature < 0 or args.sample_top_k < 0:
        raise ValueError("sample temperature and top-k cannot be negative")

    data_dir = args.data_dir.expanduser().resolve()
    consumed_tokens = args.steps * args.batch_size * args.context
    output_root = args.output_dir.expanduser().resolve()
    output_dir = (
        output_root
        / args.variant
        / f"seed-{args.seed:04d}"
        / f"tokens-{consumed_tokens}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"run output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.manifest_file is None:
        data_manifest_path = data_dir / f"wikitext103-manifest-{args.vocab_size}.json"
    else:
        data_manifest_path = args.manifest_file.expanduser()
        if not data_manifest_path.is_absolute():
            data_manifest_path = data_dir / data_manifest_path
        data_manifest_path = data_manifest_path.resolve()
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest["vocab_size"] != args.vocab_size:
        raise ValueError("data manifest vocab size differs from the requested model")
    tokenizer_path = data_dir / data_manifest["tokenizer"]
    if file_sha256(tokenizer_path) != data_manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer file hash differs from the data manifest")
    sample_tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    train_tokens, _ = get_data(data_dir, args.vocab_size, "train", data_manifest)
    valid_tokens, valid_bytes = get_data(data_dir, args.vocab_size, "valid", data_manifest)
    test_data = (
        get_data(data_dir, args.vocab_size, "test", data_manifest) if args.eval_test else None
    )

    schedule_name = (
        f"data-{data_manifest['splits']['train']['ids_sha256'][:10]}-seed-{args.seed:04d}"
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
    initial_checkpoint_sha256 = None
    initial_checkpoint_path = None
    if args.init_checkpoint is not None:
        initial_checkpoint_path = args.init_checkpoint.expanduser().resolve()
        if not initial_checkpoint_path.is_file():
            raise FileNotFoundError(initial_checkpoint_path)
        source_summary_path = initial_checkpoint_path.parent / "summary.json"
        if source_summary_path.is_file():
            source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
            if source_summary.get("variant") != args.variant:
                raise ValueError("initial checkpoint variant differs from requested model variant")
            if source_summary.get("tokenizer_sha256") != data_manifest["tokenizer_sha256"]:
                raise ValueError("initial checkpoint and target corpus use different tokenizers")
            if source_summary.get("checkpoint_sha256") != file_sha256(initial_checkpoint_path):
                raise ValueError("initial checkpoint hash differs from its summary")
            if source_summary.get("model") != cfg.as_dict():
                raise ValueError("initial checkpoint model configuration differs from this run")
        model.load_weights(str(initial_checkpoint_path), strict=True)
        initial_checkpoint_sha256 = file_sha256(initial_checkpoint_path)
    mx.eval(model.parameters())
    params = parameter_count(model)
    source_paths = {
        "train.py": Path(__file__).resolve(),
        "model.py": Path(model_module.__file__).resolve(),
        "prepare_data.py": Path(__file__).resolve().with_name("prepare_data.py"),
        "prepare_tinystories.py": Path(__file__).resolve().with_name("prepare_tinystories.py"),
        "generate_samples.py": Path(__file__).resolve().with_name("generate_samples.py"),
    }
    source_hashes = {name: file_sha256(path) for name, path in source_paths.items()}
    project_root = Path(__file__).resolve().parents[2]
    git_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip() or None
    git_dirty = bool(
        subprocess.run(
            ["git", "status", "--short"],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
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
        "weight_decay_exclusion_policy": "none; AdamW applies to all trainable parameter tensors",
        "gradient_clipping": None,
        "parameter_dtype": str(tree_flatten(model.parameters())[0][1].dtype),
        "initialization": {
            "checkpoint": str(initial_checkpoint_path) if initial_checkpoint_path else None,
            "checkpoint_sha256": initial_checkpoint_sha256,
            "optimizer_state_restored": False,
            "optimizer_state_policy": "fresh AdamW state even when initialized from saved weights",
        },
        "eval_every_steps": args.eval_every,
        "eval_batch_windows": args.eval_batch_windows,
        "sample_generation": {
            "every_steps": args.sample_every,
            "max_new_tokens": args.sample_max_new_tokens,
            "temperature": args.sample_temperature,
            "top_k": args.sample_top_k,
            "sampling_seed_base": args.sample_seed,
            "prompts": [
                {"id": prompt_id, "text": prompt}
                for prompt_id, prompt in DEFAULT_PROMPTS
            ],
            "output_file": "samples.jsonl",
            "method": "top-k categorical sampling; recompute on the most recent max_context tokens",
        },
        "data_manifest_sha256": file_sha256(data_manifest_path),
        "data_manifest_path": str(data_manifest_path),
        "tokenizer_sha256": data_manifest["tokenizer_sha256"],
        "train_token_ids_sha256": data_manifest["splits"]["train"]["ids_sha256"],
        "batch_schedule_sha256": schedule_sha256,
        "batch_schedule": str(schedule_path),
        "source_sha256": source_hashes,
        "git_revision": git_revision,
        "git_dirty_at_run_start": git_dirty,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mlx": mx.__version__,
        "tokenizers": tokenizers.__version__,
        "device": str(mx.default_device()),
    }
    run_config["evaluation"] = {
        "target_policy": "non-overlapping blocks of up to context targets; each input block starts at the preceding token",
        "max_targets_per_split": args.eval_max_targets,
        "test_evaluated": args.eval_test,
    }
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    history_path = output_dir / "history.jsonl"

    def record(step: int, evaluation: dict) -> None:
        item = {"step": step, "training_tokens_seen": step * args.batch_size * args.context}
        item.update(evaluation)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, sort_keys=True) + "\n")
        print(json.dumps(item, sort_keys=True), flush=True)

    def emit_samples(step: int) -> None:
        if args.sample_every == 0:
            return
        output_path = output_dir / "samples.jsonl"
        with output_path.open("a", encoding="utf-8") as handle:
            for prompt_index, (prompt_id, prompt) in enumerate(DEFAULT_PROMPTS):
                rng_seed = args.sample_seed + args.seed * 100 + step * 1000 + prompt_index
                text, generated_tokens = generate_continuation(
                    model,
                    sample_tokenizer,
                    prompt,
                    max_new_tokens=args.sample_max_new_tokens,
                    temperature=args.sample_temperature,
                    top_k=args.sample_top_k,
                    rng=np.random.default_rng(rng_seed),
                )
                item = {
                    "step": step,
                    "training_tokens_seen": step * args.batch_size * args.context,
                    "variant": args.variant,
                    "training_seed": args.seed,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "text": text,
                    "generated_tokens": generated_tokens,
                    "sampling_seed": rng_seed,
                }
                serialized = json.dumps(item, ensure_ascii=False, sort_keys=True)
                handle.write(serialized + "\n")
                print("SAMPLE " + serialized, flush=True)

    initial_eval = evaluate(
        model,
        valid_tokens,
        valid_bytes,
        args.context,
        args.eval_batch_windows,
        args.eval_max_targets,
    )
    record(0, {"split": "valid", **initial_eval})
    emit_samples(0)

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
                args.eval_batch_windows,
                args.eval_max_targets,
            )
            record(step + 1, {"split": "valid", **metrics})
        if args.sample_every and (
            (step + 1) % args.sample_every == 0 or step + 1 == args.steps
        ):
            emit_samples(step + 1)

    if test_data is not None:
        test_tokens, test_bytes = test_data
        test_metrics = evaluate(
            model,
            test_tokens,
            test_bytes,
            args.context,
            args.eval_batch_windows,
            args.eval_max_targets,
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
