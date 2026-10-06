#!/usr/bin/env python3
"""Small deterministic forward/backward smoke for transferred Tensor64 F1."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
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
        raise ValueError(f"{split} IDs differ from data manifest")
    ids = np.load(path, mmap_mode="r", allow_pickle=False)
    if ids.ndim != 1 or ids.size < 2:
        raise ValueError(f"{split} IDs must be a one-dimensional token stream")
    if int(ids.max()) >= 32768:
        raise ValueError(f"{split} contains token outside Falcon vocabulary")
    return ids


def pair(ids: np.ndarray, start: int, context: int) -> tuple[mx.array, mx.array]:
    row = np.asarray(ids[start : start + context + 1], dtype=np.int32)
    if len(row) != context + 1:
        raise ValueError("not enough tokens for requested context")
    return mx.array(row[:-1][None, :]), mx.array(row[1:][None, :])


def evaluate(model: F1LM, ids: np.ndarray, *, context: int, targets: int) -> float:
    inputs, labels = pair(ids, 0, min(context, targets))
    logits = model(inputs)
    loss = nn.losses.cross_entropy(logits, labels, reduction="mean")
    mx.eval(loss)
    return float(loss.item())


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
    parser.add_argument("--context", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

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
        training_tokens=args.context,
        source_revision=f"git:{revision}",
    )
    (output_dir / "experiment.json").write_text(
        json.dumps(experiment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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
    before = evaluate(model, valid_ids, context=args.context, targets=args.context)

    inputs, labels = pair(train_ids, 0, args.context)
    loss, grads = loss_and_grad(model, inputs, labels)
    optimizer.update(model, grads)
    mx.eval(loss, model.parameters(), optimizer.state)
    train_loss = float(loss.item())

    after = evaluate(model, valid_ids, context=args.context, targets=args.context)
    checkpoint = output_dir / "model.safetensors"
    model.save_weights(str(checkpoint))

    config = {
        "experiment_id": experiment["experiment_id"],
        "candidate_id": experiment["candidate_id"],
        "fidelity": experiment["fidelity"],
        "quality_join_eligible": experiment["quality_join_eligible"],
        "implementation": experiment["implementation"],
        "seed": args.seed,
        "steps": 1,
        "batch_size": 1,
        "context": args.context,
        "training_tokens": args.context,
        "learning_rate": args.learning_rate,
        "parameter_count": parameter_count(model),
        "candidate_manifest_sha256": sha256(candidate_path),
        "data_manifest_sha256": sha256(data_manifest_path),
        "tokenizer_sha256": data_manifest["tokenizer_sha256"],
        "init_manifest_sha256": sha256(init_manifest_path),
        "init_checkpoint_sha256": init_manifest["checkpoint_sha256"],
        "git_revision": revision,
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "numpy": np.__version__,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = {
        **config,
        "validation_loss_before_nats_per_token": before,
        "train_loss_nats_per_token": train_loss,
        "validation_loss_after_nats_per_token": after,
        "checkpoint_sha256": sha256(checkpoint),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "experiment_id": experiment["experiment_id"],
        "fidelity": experiment["fidelity"],
        "quality_join_eligible": experiment["quality_join_eligible"],
        "validation_loss_before": before,
        "train_loss": train_loss,
        "validation_loss_after": after,
        "checkpoint_sha256": summary["checkpoint_sha256"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
