#!/usr/bin/env python3
"""Evaluate one frozen miniature checkpoint in FP32 and weight-only INT8/INT4."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from model import MiniatureLM, model_config
from quantize_evaluate import quantize_per_row
from train import evaluate, get_data


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("valid", "test"), default=("valid", "test"))
    parser.add_argument("--eval-batch-windows", type=int, default=16)
    args = parser.parse_args()
    if args.eval_batch_windows < 1:
        raise ValueError("evaluation batch size must be positive")

    data_dir = args.data_dir.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"evaluation output already exists: {output}")
    summary_path = run_dir / "summary.json"
    checkpoint = run_dir / "model.safetensors"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_tokens = (
        int(summary["steps"])
        * int(summary["batch_size"])
        * int(summary["context"])
    )
    if expected_tokens != int(summary["training_tokens"]):
        raise ValueError(f"run token accounting differs in {summary_path}")
    if summary.get("evaluation", {}).get("test_evaluated"):
        raise ValueError("the test split was already evaluated during training")
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != summary["checkpoint_sha256"]:
        raise ValueError(f"checkpoint hash differs from summary: {checkpoint}")

    vocab = int(summary["model"]["vocab_size"])
    context = int(summary["context"])
    if args.manifest_file is None:
        manifest_path = data_dir / f"wikitext103-manifest-{vocab}.json"
    else:
        manifest_path = args.manifest_file.expanduser()
        if not manifest_path.is_absolute():
            manifest_path = data_dir / manifest_path
        manifest_path = manifest_path.resolve()
    manifest_hash = file_sha256(manifest_path)
    if manifest_hash != summary["data_manifest_sha256"]:
        raise ValueError("checkpoint and dataset manifest hashes do not match")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != summary["tokenizer_sha256"]:
        raise ValueError("checkpoint and dataset manifest use different tokenizers")

    splits = {}
    for split in args.splits:
        if split not in manifest.get("splits", {}):
            raise ValueError(f"requested split {split!r} is absent from {manifest_path}")
        tokens, token_bytes = get_data(data_dir, vocab, split, manifest)
        splits[split] = (tokens, token_bytes)

    mx.random.seed(int(summary["seed"]))
    model = MiniatureLM(model_config(summary["variant"], vocab, context))
    model.load_weights(str(checkpoint), strict=True)
    mx.eval(model.parameters())
    fp32_parameters = tree_flatten(model.parameters())
    metrics = {
        "fp32": {
            split: evaluate(
                model,
                tokens,
                token_bytes,
                context,
                args.eval_batch_windows,
            )
            for split, (tokens, token_bytes) in splits.items()
        }
    }

    quantized_results = {}
    for bits, label in ((8, "int8"), (4, "int4")):
        quantized_parameters, storage = quantize_per_row(fp32_parameters, bits)
        model.load_weights(quantized_parameters, strict=True)
        mx.eval(model.parameters())
        quantized_results[label] = {
            "storage": storage,
            "metrics": {
                split: evaluate(
                    model,
                    tokens,
                    token_bytes,
                    context,
                    args.eval_batch_windows,
                )
                for split, (tokens, token_bytes) in splits.items()
            },
        }
    metrics["weight_only_quantization"] = quantized_results

    result = {
        "evaluation_script_sha256": file_sha256(Path(__file__).resolve()),
        "variant": summary["variant"],
        "seed": int(summary["seed"]),
        "steps": int(summary["steps"]),
        "training_tokens": int(summary["training_tokens"]),
        "checkpoint_sha256": checkpoint_hash,
        "data_manifest_sha256": manifest_hash,
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "evaluation_batch_windows": args.eval_batch_windows,
        "compute": "MLX GPU; quantized weights dequantized for FP32 inference",
        **metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    print(f"Wrote evaluation to {output}", flush=True)


if __name__ == "__main__":
    main()
