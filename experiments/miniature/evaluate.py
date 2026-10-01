#!/usr/bin/env python3
"""Evaluate frozen miniature checkpoints on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx

from model import MiniatureLM, model_config
from train import evaluate, file_sha256, get_data


VARIANTS = ("dense_gqa", "shortconv_periodic_gqa")
SEEDS = (42, 43, 44)
TRAINING_TOKENS = 10_000_384


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--eval-batch-windows", type=int, default=16)
    args = parser.parse_args()
    if args.eval_batch_windows < 1:
        raise ValueError("evaluation batch size must be positive")

    data_dir = args.data_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    result_path = run_root / "test-results.json"
    if result_path.exists():
        raise FileExistsError(f"test results already exist: {result_path}")
    results = []
    manifest_hashes = set()
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = (
                run_root
                / variant
                / f"seed-{seed:04d}"
                / f"tokens-{TRAINING_TOKENS}"
            )
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["variant"] != variant or summary["seed"] != seed:
                raise ValueError(f"run identity mismatch in {summary_path}")
            if summary["steps"] != 4883 or summary["training_tokens"] != TRAINING_TOKENS:
                raise ValueError(f"run is not a frozen full-budget checkpoint: {summary_path}")
            if summary["evaluation"]["test_evaluated"]:
                raise ValueError("test split was already evaluated during training")

            checkpoint = run_dir / "model.safetensors"
            checkpoint_hash = file_sha256(checkpoint)
            if checkpoint_hash != summary["checkpoint_sha256"]:
                raise ValueError(f"checkpoint hash differs from summary: {checkpoint}")

            vocab = int(summary["model"]["vocab_size"])
            context = int(summary["context"])
            manifest_path = data_dir / f"wikitext103-manifest-{vocab}.json"
            manifest_hash = file_sha256(manifest_path)
            manifest_hashes.add(manifest_hash)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["tokenizer_sha256"] != summary["tokenizer_sha256"]:
                raise ValueError("checkpoint and data manifest use different tokenizers")
            tokens, token_bytes = get_data(data_dir, vocab, "test", manifest)

            mx.random.seed(seed)
            cfg = model_config(variant, vocab, context)
            model = MiniatureLM(cfg)
            model.load_weights(str(checkpoint), strict=True)
            mx.eval(model.parameters())
            metrics = evaluate(
                model,
                tokens,
                token_bytes,
                context,
                args.eval_batch_windows,
            )
            result = {
                "variant": variant,
                "seed": seed,
                "steps": summary["steps"],
                "training_tokens": summary["training_tokens"],
                "checkpoint_sha256": checkpoint_hash,
                "data_manifest_sha256": manifest_hash,
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "split": "test",
                **metrics,
            }
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    if len(manifest_hashes) != 1:
        raise ValueError("the six checkpoints were not evaluated against one data manifest")
    output = {
        "evaluation_script_sha256": file_sha256(Path(__file__).resolve()),
        "data_manifest_sha256": next(iter(manifest_hashes)),
        "evaluation_batch_windows": args.eval_batch_windows,
        "results": results,
    }
    result_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote held-out results to {result_path}", flush=True)


if __name__ == "__main__":
    main()
