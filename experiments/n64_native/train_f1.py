#!/usr/bin/env python3
"""Bounded topology-faithful recovery trainer for transferred Tensor64 F1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from f1_model import F1LM, parameter_count
from f1_transfer import build_topology_training_experiment


EXPECTED_PARAMETER_COUNT = 48_315_200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ids(data_dir: Path, manifest: dict, split: str) -> np.ndarray:
    record = manifest["splits"][split]
    path = data_dir / record["ids_file"]
    if sha256(path) != record["ids_sha256"]:
        raise ValueError(f"{split} token IDs differ from data manifest")
    ids = np.load(path, mmap_mode="r", allow_pickle=False)
    if ids.ndim != 1 or ids.size < 2:
        raise ValueError(f"{split} IDs must be a one-dimensional token stream")
    if int(ids.max()) >= 32768:
        raise ValueError(f"{split} contains token outside Falcon vocabulary")
    return ids


def make_schedule(
    path: Path,
    *,
    token_count: int,
    steps: int,
    context: int,
    seed: int,
) -> np.ndarray:
    if path.exists():
        schedule = np.load(path, allow_pickle=False)
        if schedule.shape != (steps,):
            raise ValueError("existing F1 schedule shape differs from requested run")
        return schedule
    rng = np.random.Generator(np.random.PCG64(seed))
    schedule = rng.integers(
        0,
        token_count - context - 1,
        size=(steps,),
        dtype=np.int64,
    )
    np.save(path, schedule, allow_pickle=False)
    return schedule


def pair(ids: np.ndarray, start: int, context: int) -> tuple[mx.array, mx.array]:
    row = np.asarray(ids[start : start + context + 1], dtype=np.int32)
    if len(row) != context + 1:
        raise ValueError("not enough tokens for requested context")
    return mx.array(row[:-1][None, :]), mx.array(row[1:][None, :])


def evaluate(
    model: F1LM,
    ids: np.ndarray,
    *,
    context: int,
    max_targets: int,
) -> dict[str, float | int]:
    total_nll = 0.0
    total_targets = 0
    start = 0
    while total_targets < max_targets and start + 1 < len(ids):
        count = min(context, max_targets - total_targets, len(ids) - start - 1)
        inputs, labels = pair(ids, start, count)
        logits = model(inputs)
        losses = nn.losses.cross_entropy(logits, labels, reduction="none")
        mx.eval(losses)
        total_nll += float(mx.sum(losses).item())
        total_targets += count
        start += count
    mean_loss = total_nll / total_targets
    return {
        "tokens": total_targets,
        "negative_log_likelihood_nats": total_nll,
        "loss_nats_per_token": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
    }


def git_revision(repo_root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--init-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=16)
    parser.add_argument("--eval-max-targets", type=int, default=64)
    args = parser.parse_args()
    if args.steps <= 0 or args.context <= 0:
        raise ValueError("steps and context must be positive")
    if args.warmup_steps <= 0 or args.eval_every <= 0:
        raise ValueError("warmup/eval cadence must be positive")

    repo_root = Path(__file__).resolve().parents[2]
    candidate_path = args.candidate.resolve()
    data_dir = args.data_dir.resolve()
    init_dir = args.init_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    data_manifest_path = data_dir / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    init_manifest_path = init_dir / "manifest.json"
    init_manifest = json.loads(init_manifest_path.read_text(encoding="utf-8"))
    init_checkpoint = init_dir / "model.safetensors"

    if sha256(init_checkpoint) != init_manifest["checkpoint_sha256"]:
        raise ValueError("transferred init checkpoint hash mismatch")
    if init_manifest["candidate_id"] != candidate["candidate_id"]:
        raise ValueError("transferred init candidate mismatch")
    if init_manifest["quality_join_eligible"] is not False:
        raise ValueError("topology transferred init must not be quality-join eligible")

    train_ids = load_ids(data_dir, data_manifest, "train")
    valid_ids = load_ids(data_dir, data_manifest, "valid")
    revision = git_revision(repo_root)
    training_tokens = args.steps * args.context
    experiment = build_topology_training_experiment(
        candidate=candidate,
        dataset={
            "dataset_id": (
                f"{data_manifest['dataset']}@{data_manifest['dataset_revision']}"
                f":rows-{data_manifest['splits']['train']['row_count']}"
            ),
            "manifest_sha256": sha256(data_manifest_path),
        },
        seed=args.seed,
        training_tokens=training_tokens,
        source_revision=f"git:{revision}",
    )
    (output_dir / "experiment.json").write_text(
        json.dumps(experiment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    schedule_path = output_dir / "schedule.npy"
    schedule = make_schedule(
        schedule_path,
        token_count=len(train_ids),
        steps=args.steps,
        context=args.context,
        seed=args.seed,
    )

    mx.random.seed(args.seed)
    model = F1LM()
    model.load_weights(str(init_checkpoint))
    mx.eval(model.parameters())
    if parameter_count(model) != EXPECTED_PARAMETER_COUNT:
        raise ValueError("F1 parameter count mismatch after loading transfer checkpoint")

    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.1)

    def loss_fn(current: F1LM, inputs: mx.array, labels: mx.array) -> mx.array:
        return nn.losses.cross_entropy(current(inputs), labels, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    config = {
        "experiment_id": experiment["experiment_id"],
        "candidate_id": experiment["candidate_id"],
        "fidelity": experiment["fidelity"],
        "quality_join_eligible": experiment["quality_join_eligible"],
        "implementation": experiment["implementation"],
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": 1,
        "context": args.context,
        "training_tokens": training_tokens,
        "learning_rate_peak": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "weight_decay": 0.1,
        "eval_every_steps": args.eval_every,
        "eval_max_targets": args.eval_max_targets,
        "parameter_count": parameter_count(model),
        "candidate_manifest_sha256": sha256(candidate_path),
        "data_manifest_sha256": sha256(data_manifest_path),
        "tokenizer_sha256": data_manifest["tokenizer_sha256"],
        "init_manifest_sha256": sha256(init_manifest_path),
        "init_checkpoint_sha256": init_manifest["checkpoint_sha256"],
        "schedule_sha256": sha256(schedule_path),
        "git_revision": revision,
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "numpy": np.__version__,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    history_path = output_dir / "history.jsonl"

    def record(step: int, metrics: dict) -> None:
        row = {
            "step": step,
            "training_tokens_seen": step * args.context,
            **metrics,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    record(
        0,
        {
            "split": "valid",
            **evaluate(
                model,
                valid_ids,
                context=args.context,
                max_targets=args.eval_max_targets,
            ),
        },
    )

    start_time = time.perf_counter()
    latest_train_loss = None
    for step in range(1, args.steps + 1):
        warmup = min(1.0, step / args.warmup_steps)
        progress = (step - 1) / max(args.steps - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.learning_rate = args.learning_rate * warmup * cosine

        inputs, labels = pair(train_ids, int(schedule[step - 1]), args.context)
        loss, grads = loss_and_grad(model, inputs, labels)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        latest_train_loss = float(loss.item())

        if step % args.eval_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - start_time
            print(
                f"step={step}/{args.steps} tokens={step * args.context} "
                f"train_loss={latest_train_loss:.6f} "
                f"steps_per_second={step / elapsed:.4f}",
                flush=True,
            )
            record(
                step,
                {
                    "split": "valid",
                    **evaluate(
                        model,
                        valid_ids,
                        context=args.context,
                        max_targets=args.eval_max_targets,
                    ),
                },
            )

    checkpoint = output_dir / "model.safetensors"
    model.save_weights(str(checkpoint))
    rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = {
        **config,
        "initial_validation": rows[0],
        "final_validation": rows[-1],
        "final_train_loss_nats_per_token": latest_train_loss,
        "checkpoint_sha256": sha256(checkpoint),
        "history_sha256": sha256(history_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "experiment_id": experiment["experiment_id"],
        "training_tokens": training_tokens,
        "initial_validation_loss": rows[0]["loss_nats_per_token"],
        "final_validation_loss": rows[-1]["loss_nats_per_token"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "quality_join_eligible": experiment["quality_join_eligible"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
