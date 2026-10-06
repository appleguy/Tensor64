#!/usr/bin/env python3
"""Run deterministic topology- or candidate-faithful pilots for N64-native F2."""

from __future__ import annotations

import argparse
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
from mlx.utils import tree_flatten

from f2_model import F2Config, F2LM, parameter_count
from f2_numeric_coverage import numeric_coverage
from tensor64_codesign.training_experiment import build_training_experiment


EXPECTED_FAMILY = "f2_native_dense_recurrent_hybrid"
EXPECTED_PARAMETER_COUNT = 54_044_032

NUMERIC_MODE_PROVENANCE = {
    "float": {
        "implementation_name": "mlx-f2-topology-float-v1",
        "numeric_fidelity": "topology_float",
        "experiment_fidelity": "topology_faithful",
    },
    "recurrent_contract": {
        "implementation_name": "mlx-f2-recurrent-contract-v1",
        "numeric_fidelity": "partial_target",
        "experiment_fidelity": "topology_faithful",
    },
    "dense_contract": {
        "implementation_name": "mlx-f2-dense-contract-v1",
        "numeric_fidelity": "partial_target",
        "experiment_fidelity": "topology_faithful",
    },
    "integration_contract": {
        "implementation_name": "mlx-f2-integration-contract-v1",
        "numeric_fidelity": "candidate_exact",
        "experiment_fidelity": "candidate_faithful",
    },
}


def numeric_mode_provenance(numeric_mode: str) -> dict[str, str]:
    try:
        return dict(NUMERIC_MODE_PROVENANCE[numeric_mode])
    except KeyError as exc:
        raise ValueError(f"unsupported F2 numeric mode {numeric_mode!r}") from exc


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ids(data_dir: Path, manifest: dict, split: str) -> np.ndarray:
    record = manifest["splits"][split]
    path = data_dir / record["ids_file"]
    if sha256(path) != record["ids_sha256"]:
        raise ValueError(f"{split} token IDs differ from the pilot manifest")
    ids = np.load(path, mmap_mode="r", allow_pickle=False)
    if ids.ndim != 1 or ids.size < 2:
        raise ValueError(f"{split} token IDs must be a one-dimensional nonempty stream")
    if int(ids.max()) >= 32768:
        raise ValueError(f"{split} contains token IDs outside Falcon vocabulary")
    return ids


def load_or_make_schedule(
    path: Path,
    *,
    token_count: int,
    steps: int,
    batch_size: int,
    context: int,
    seed: int,
) -> np.ndarray:
    shape = (steps, batch_size)
    if path.exists():
        schedule = np.load(path, mmap_mode="r", allow_pickle=False)
        if schedule.shape != shape:
            raise ValueError("existing F2 schedule shape differs from requested run")
        return schedule
    rng = np.random.Generator(np.random.PCG64(seed))
    schedule = rng.integers(
        0,
        token_count - context - 1,
        size=shape,
        dtype=np.int64,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, schedule, allow_pickle=False)
    return schedule


def batch_from_starts(
    token_ids: np.ndarray,
    starts: np.ndarray,
    context: int,
) -> tuple[mx.array, mx.array]:
    rows = np.stack(
        [token_ids[int(start) : int(start) + context + 1] for start in starts]
    ).astype(np.int32)
    return mx.array(rows[:, :-1]), mx.array(rows[:, 1:])


def evaluate(
    model: F2LM,
    token_ids: np.ndarray,
    *,
    context: int,
    max_targets: int,
) -> dict[str, float | int]:
    target_limit = min(len(token_ids) - 1, max_targets)
    if target_limit < 1:
        raise ValueError("validation split needs at least two tokens")
    total_nll = 0.0
    total_targets = 0
    target_start = 1
    while target_start <= target_limit:
        count = min(context, target_limit - target_start + 1)
        inputs = np.zeros((1, context), dtype=np.int32)
        labels = np.zeros((1, context), dtype=np.int32)
        mask = np.zeros((1, context), dtype=np.float32)
        source_start = target_start - 1
        inputs[0, :count] = token_ids[source_start : source_start + count]
        labels[0, :count] = token_ids[target_start : target_start + count]
        mask[0, :count] = 1.0
        logits = model(mx.array(inputs))
        losses = nn.losses.cross_entropy(
            logits, mx.array(labels), reduction="none"
        )
        total_nll += float(mx.sum(losses * mx.array(mask)).item())
        total_targets += count
        target_start += count
    mean = total_nll / total_targets
    return {
        "tokens": total_targets,
        "negative_log_likelihood_nats": total_nll,
        "loss_nats_per_token": mean,
        "perplexity": math.exp(mean),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-max-targets", type=int, default=1024)
    parser.add_argument(
        "--numeric-mode",
        choices=tuple(NUMERIC_MODE_PROVENANCE),
        default="float",
    )
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.context < 1:
        raise ValueError("steps, batch size, and context must be positive")
    if args.context > F2Config().max_context:
        raise ValueError("context exceeds F2 candidate context length")
    if args.warmup_steps < 1 or args.eval_every < 1 or args.eval_max_targets < 1:
        raise ValueError("warmup/eval settings must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning rate must be positive")

    candidate_path = args.candidate.expanduser().resolve()
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate["architecture"]["family"] != EXPECTED_FAMILY:
        raise ValueError("train_f2.py requires the F2 candidate manifest")
    if candidate["training"]["parameter_count"] != EXPECTED_PARAMETER_COUNT:
        raise ValueError("F2 candidate parameter ledger differs from trainer contract")
    if candidate["architecture"]["vocabulary_size"] != 32768:
        raise ValueError("F2 candidate vocabulary differs from trainer contract")

    data_dir = args.data_dir.expanduser().resolve()
    data_manifest_path = data_dir / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if data_manifest["vocab_size"] != 32768:
        raise ValueError("F2 pilot dataset must use Falcon 32768-token vocabulary")
    train_ids = load_ids(data_dir, data_manifest, "train")
    valid_ids = load_ids(data_dir, data_manifest, "valid")

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parents[2]
    git_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    mode_provenance = numeric_mode_provenance(args.numeric_mode)
    coverage = numeric_coverage()
    if (
        mode_provenance["numeric_fidelity"] == "candidate_exact"
        and not coverage["candidate_exact_ready"]
    ):
        raise ValueError(
            "candidate-exact F2 training requires complete numeric coverage"
        )
    implementation = {
        "name": mode_provenance["implementation_name"],
        "architecture_family": EXPECTED_FAMILY,
        "source_revision": f"git:{git_revision}",
        "numeric_fidelity": mode_provenance["numeric_fidelity"],
    }
    training_tokens = args.steps * args.batch_size * args.context
    experiment = build_training_experiment(
        candidate=candidate,
        fidelity=mode_provenance["experiment_fidelity"],
        implementation=implementation,
        dataset={
            "dataset_id": (
                f"{data_manifest['dataset']}@{data_manifest['dataset_revision']}"
                f":rows-{data_manifest['splits']['train']['row_count']}"
            ),
            "manifest_sha256": sha256(data_manifest_path),
        },
        seed=args.seed,
        training_tokens=training_tokens,
    )
    (output_dir / "experiment.json").write_text(
        json.dumps(experiment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    schedule_path = (
        output_dir
        / "schedule.npy"
    )
    schedule = load_or_make_schedule(
        schedule_path,
        token_count=len(train_ids),
        steps=args.steps,
        batch_size=args.batch_size,
        context=args.context,
        seed=args.seed,
    )

    mx.random.seed(args.seed)
    model = F2LM(F2Config(numeric_mode=args.numeric_mode))
    mx.eval(model.parameters())
    params = parameter_count(model)
    if params != EXPECTED_PARAMETER_COUNT:
        raise ValueError(f"F2 model parameter count drifted to {params}")

    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.1)

    def loss_fn(current: F2LM, inputs: mx.array, labels: mx.array) -> mx.array:
        return nn.losses.cross_entropy(
            current(inputs), labels, reduction="mean"
        )

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    config = {
        "experiment_id": experiment["experiment_id"],
        "candidate_id": experiment["candidate_id"],
        "quality_join_eligible": experiment["quality_join_eligible"],
        "fidelity": experiment["fidelity"],
        "implementation": implementation,
        "candidate_manifest": str(candidate_path),
        "candidate_manifest_sha256": sha256(candidate_path),
        "data_manifest": str(data_manifest_path),
        "data_manifest_sha256": sha256(data_manifest_path),
        "tokenizer_sha256": data_manifest["tokenizer_sha256"],
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "context": args.context,
        "numeric_mode": args.numeric_mode,
        "numeric_coverage": coverage,
        "training_tokens": training_tokens,
        "learning_rate_peak": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "weight_decay": 0.1,
        "eval_every_steps": args.eval_every,
        "eval_max_targets": args.eval_max_targets,
        "parameter_count": params,
        "git_revision": git_revision,
        "source_sha256": {
            name: sha256(Path(__file__).resolve().with_name(name))
            for name in (
                "train_f2.py",
                "f2_model.py",
                "f2_numerics.py",
                "f2_quantization.py",
                "f2_fake_quant.py",
                "f2_dense_quant.py",
                "f2_embedding.py",
                "f2_output_head.py",
                "f2_scale_metadata.py",
                "f2_numeric_coverage.py",
            )
        },
        "schedule_sha256": sha256(schedule_path),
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
            "training_tokens_seen": step * args.batch_size * args.context,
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

    start = time.perf_counter()
    for step in range(args.steps):
        lr_scale = min(1.0, (step + 1) / args.warmup_steps)
        progress = step / max(args.steps - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.learning_rate = args.learning_rate * lr_scale * cosine

        inputs, labels = batch_from_starts(
            train_ids, schedule[step], args.context
        )
        loss, grads = loss_and_grad(model, inputs, labels)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        if step + 1 == args.steps or (step + 1) % args.eval_every == 0:
            elapsed = time.perf_counter() - start
            print(
                f"step={step + 1}/{args.steps} "
                f"tokens={(step + 1) * args.batch_size * args.context} "
                f"train_loss={float(loss.item()):.6f} "
                f"steps_per_second={(step + 1) / elapsed:.4f}",
                flush=True,
            )
            record(
                step + 1,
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
    mx.save_safetensors(str(checkpoint), dict(tree_flatten(model.parameters())))
    summary = {
        **config,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "history_sha256": sha256(history_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "experiment_id": experiment["experiment_id"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "quality_join_eligible": experiment["quality_join_eligible"],
        "training_tokens": training_tokens,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
