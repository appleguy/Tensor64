#!/usr/bin/env python3
"""Generate reproducible, WikiText-style continuations from miniature checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from model import MiniatureLM, model_config


VARIANTS = ("dense_gqa", "shortconv_periodic_gqa")
SEEDS = (42, 43, 44)
TRAINING_TOKENS = 10_000_384
DEFAULT_PROMPTS = (
    ("three_word_prompt", "In 1945 Japan"),
    ("eight_word_prompt", "During the early years of the twentieth century,"),
    (
        "sixteen_word_prompt",
        "The main reason for the change was the growing cost of maintaining equipment across the region",
    ),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_continuation(
    model: MiniatureLM,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
) -> tuple[str, int]:
    """Sample one continuation, recomputing the bounded context at each step."""
    token_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not token_ids:
        raise ValueError("prompt encodes to no tokens")
    context = model.cfg.max_context
    vocab_size = model.cfg.vocab_size
    for _ in range(max_new_tokens):
        input_ids = mx.array(np.asarray(token_ids[-context:], dtype=np.int32)[None, :])
        logits = model(input_ids)[0, -1, :]
        mx.eval(logits)
        scores = np.asarray(logits, dtype=np.float64)
        if scores.shape != (vocab_size,):
            raise ValueError(f"model returned unexpected logits shape {scores.shape}")
        if temperature <= 0.0:
            next_token = int(np.argmax(scores))
        else:
            scaled = scores / temperature
            if 0 < top_k < vocab_size:
                keep = np.argpartition(scaled, -top_k)[-top_k:]
                candidates = scaled[keep]
            else:
                keep = np.arange(vocab_size)
                candidates = scaled
            candidates = candidates - candidates.max()
            probabilities = np.exp(candidates)
            probabilities /= probabilities.sum()
            next_token = int(rng.choice(keep, p=probabilities))
        token_ids.append(next_token)
    return tokenizer.decode(token_ids), max_new_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=6400)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0 or args.top_k < 0:
        raise ValueError(
            "max-new-tokens must be positive; temperature and top-k cannot be negative"
        )

    data_dir = args.data_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    manifest_path = data_dir / "wikitext103-manifest-8192.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer_path = data_dir / manifest["tokenizer"]
    tokenizer_hash = file_sha256(tokenizer_path)
    if tokenizer_hash != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer hash differs from the data manifest")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    output = args.output or run_root / "generated-samples.jsonl"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"sample output already exists: {output}; pass --overwrite to replace it")

    records = []
    for variant in args.variants:
        for seed in args.seeds:
            run_dir = run_root / variant / f"seed-{seed:04d}" / f"tokens-{TRAINING_TOKENS}"
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["variant"] != variant or summary["seed"] != seed:
                raise ValueError(f"run identity mismatch in {summary_path}")
            checkpoint = run_dir / "model.safetensors"
            checkpoint_hash = file_sha256(checkpoint)
            if checkpoint_hash != summary["checkpoint_sha256"]:
                raise ValueError(f"checkpoint hash differs from summary: {checkpoint}")
            if summary["tokenizer_sha256"] != tokenizer_hash:
                raise ValueError("checkpoint and tokenizer hashes do not match")

            mx.random.seed(seed)
            config = model_config(
                variant,
                int(summary["model"]["vocab_size"]),
                int(summary["context"]),
            )
            model = MiniatureLM(config)
            model.load_weights(str(checkpoint), strict=True)
            mx.eval(model.parameters())
            for prompt_index, (prompt_id, prompt) in enumerate(DEFAULT_PROMPTS):
                rng_seed = args.sample_seed + seed * 100 + prompt_index
                text, generated_tokens = generate_continuation(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    rng=np.random.default_rng(rng_seed),
                )
                record = {
                    "variant": variant,
                    "training_seed": seed,
                    "training_tokens": summary["training_tokens"],
                    "checkpoint_sha256": checkpoint_hash,
                    "tokenizer_sha256": tokenizer_hash,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "text": text,
                    "generated_tokens": generated_tokens,
                    "decode": {
                        "method": "top-k categorical sampling",
                        "temperature": args.temperature,
                        "top_k": args.top_k,
                        "sampling_seed": rng_seed,
                        "context_policy": "recompute full model on the most recent 128 tokens for each next token",
                    },
                }
                records.append(record)
                print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)

    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Wrote {len(records)} samples to {output}", flush=True)


if __name__ == "__main__":
    main()
