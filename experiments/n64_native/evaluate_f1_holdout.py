#!/usr/bin/env python3
"""Broader teacher-forced holdout evaluation for F1 recovery diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as load_mlx_model
from transformers import AutoTokenizer

from f1_model import F1LM


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_valid_ids(data_dir: Path) -> tuple[np.ndarray, dict]:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["splits"]["valid"]
    ids_path = data_dir / record["ids_file"]
    if sha256(ids_path) != record["ids_sha256"]:
        raise ValueError("validation IDs differ from dataset manifest")
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    return ids, manifest


def decode_counts(
    counts: Counter[int],
    tokenizer,
    *,
    limit: int = 12,
) -> list[dict[str, object]]:
    return [
        {
            "token_id": int(token),
            "count": int(count),
            "text": tokenizer.decode([int(token)], skip_special_tokens=False),
        }
        for token, count in counts.most_common(limit)
    ]


def evaluate_model(
    name: str,
    model,
    ids: np.ndarray,
    tokenizer,
    *,
    context: int,
    max_targets: int,
) -> dict[str, object]:
    total_nll = 0.0
    total_targets = 0
    top1_correct = 0
    predicted_731 = 0
    target_731 = 0
    prediction_counts: Counter[int] = Counter()
    chunk_losses: list[float] = []

    start = 0
    while total_targets < max_targets:
        count = min(
            context,
            max_targets - total_targets,
            len(ids) - start - 1,
        )
        if count <= 0:
            break
        row = np.asarray(ids[start : start + count + 1], dtype=np.int32)
        inputs = mx.array(row[:-1][None, :])
        labels = mx.array(row[1:][None, :])
        logits = model(inputs)
        losses = nn.losses.cross_entropy(logits, labels, reduction="none")
        predictions = mx.argmax(logits, axis=-1)
        mx.eval(losses, predictions)

        losses_np = np.asarray(
            losses.astype(mx.float32), dtype=np.float64
        ).reshape(-1)
        pred_np = np.asarray(predictions, dtype=np.int32).reshape(-1)
        target_np = row[1:]

        chunk_nll = float(losses_np.sum())
        total_nll += chunk_nll
        total_targets += count
        chunk_losses.append(chunk_nll / count)
        top1_correct += int(np.sum(pred_np == target_np))
        predicted_731 += int(np.sum(pred_np == 731))
        target_731 += int(np.sum(target_np == 731))
        prediction_counts.update(int(x) for x in pred_np)
        start += count

    mean_nll = total_nll / total_targets
    chunk_array = np.asarray(chunk_losses, dtype=np.float64)
    result = {
        "name": name,
        "targets": total_targets,
        "context": context,
        "loss_nats_per_token": mean_nll,
        "perplexity": math.exp(min(mean_nll, 80.0)),
        "top1_accuracy": top1_correct / total_targets,
        "predicted_token_731_fraction": predicted_731 / total_targets,
        "target_token_731_fraction": target_731 / total_targets,
        "unique_predicted_tokens": len(prediction_counts),
        "most_common_predictions": decode_counts(prediction_counts, tokenizer),
        "chunk_loss": {
            "count": len(chunk_losses),
            "mean": float(chunk_array.mean()),
            "stddev_population": float(chunk_array.std()),
            "minimum": float(chunk_array.min()),
            "maximum": float(chunk_array.max()),
        },
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--recovered-checkpoint", type=Path, required=True)
    ap.add_argument("--recovery-summary", type=Path, required=True)
    ap.add_argument("--falcon-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--max-targets", type=int, default=4096)
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    init_path = args.init_checkpoint.resolve()
    recovered_path = args.recovered_checkpoint.resolve()
    recovery_summary_path = args.recovery_summary.resolve()
    falcon_dir = args.falcon_dir.resolve()
    output = args.output.resolve()

    recovery_summary = json.loads(
        recovery_summary_path.read_text(encoding="utf-8")
    )
    if sha256(recovered_path) != recovery_summary["checkpoint_sha256"]:
        raise ValueError("recovered checkpoint differs from recovery summary")

    ids, dataset_manifest = load_valid_ids(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(falcon_dir))

    init = F1LM()
    init.load_weights(str(init_path))
    mx.eval(init.parameters())
    recovered = F1LM()
    recovered.load_weights(str(recovered_path))
    mx.eval(recovered.parameters())
    falcon, _ = load_mlx_model(str(falcon_dir), lazy=False)

    models = [
        evaluate_model(
            "f1_transferred_init",
            init,
            ids,
            tokenizer,
            context=args.context,
            max_targets=args.max_targets,
        ),
        evaluate_model(
            "f1_recovered_2048t",
            recovered,
            ids,
            tokenizer,
            context=args.context,
            max_targets=args.max_targets,
        ),
        evaluate_model(
            "falcon_h1_tiny_90m",
            falcon,
            ids,
            tokenizer,
            context=args.context,
            max_targets=args.max_targets,
        ),
    ]

    document = {
        "artifact_kind": "tensor64_f1_broad_holdout_diagnostic",
        "schema_version": 1,
        "evaluation": {
            "split": "valid",
            "context": args.context,
            "max_targets": args.max_targets,
            "state_policy": (
                "Each contiguous context-sized chunk is evaluated independently; "
                "recurrent/KV state does not carry across chunk boundaries."
            ),
        },
        "dataset": {
            "id": (
                f"{dataset_manifest['dataset']}@"
                f"{dataset_manifest['dataset_revision']}"
            ),
            "manifest_sha256": sha256(data_dir / "manifest.json"),
            "tokenizer_sha256": dataset_manifest["tokenizer_sha256"],
        },
        "checkpoints": {
            "f1_transferred_init_sha256": sha256(init_path),
            "f1_recovered_sha256": sha256(recovered_path),
            "falcon_model_sha256": sha256(falcon_dir / "model.safetensors"),
        },
        "models": models,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "models": len(models)}))


if __name__ == "__main__":
    main()
