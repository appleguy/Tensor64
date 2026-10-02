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
DEFAULT_TRAINING_TOKENS = 10_000_384
DEFAULT_PROMPTS = (
    ("three_word_prompt", "In 1945 Japan"),
    ("eight_word_prompt", "During the early years of the twentieth century,"),
    (
        "sixteen_word_prompt",
        "The main reason for the change was the growing cost of maintaining equipment across the region",
    ),
)
MAX_EVAL_CONTEXT = 128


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
    no_repeat_ngram_size: int = 0,
) -> tuple[str, list[int]]:
    """Sample one continuation, recomputing the bounded context at each step."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    token_ids = list(prompt_ids)
    if not token_ids:
        raise ValueError("prompt encodes to no tokens")
    context = model.cfg.max_context
    vocab_size = model.cfg.vocab_size
    for _ in range(max_new_tokens):
        input_ids = mx.array(np.asarray(token_ids[-context:], dtype=np.int32)[None, :])
        logits = model(input_ids)[0, -1, :]
        mx.eval(logits)
        scores = np.asarray(logits, dtype=np.float64).copy()
        if scores.shape != (vocab_size,):
            raise ValueError(f"model returned unexpected logits shape {scores.shape}")
        if no_repeat_ngram_size >= 2 and len(token_ids) >= no_repeat_ngram_size - 1:
            prefix = tuple(token_ids[-(no_repeat_ngram_size - 1) :])
            blocked = {
                token_ids[start + no_repeat_ngram_size - 1]
                for start in range(len(token_ids) - no_repeat_ngram_size + 1)
                if tuple(token_ids[start : start + no_repeat_ngram_size - 1]) == prefix
            }
            if blocked:
                scores[list(blocked)] = -np.inf
        if not np.isfinite(scores).any():
            raise RuntimeError("decoding constraints removed every finite token score")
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
    return tokenizer.decode(token_ids), token_ids[len(prompt_ids) :]


def load_prompts(path: Path | None) -> tuple[list[tuple[str, str, str | None]], str | None]:
    if path is None:
        return [(prompt_id, prompt, None) for prompt_id, prompt in DEFAULT_PROMPTS], None
    prompts_path = path.expanduser().resolve()
    raw = prompts_path.read_bytes()
    prompts = []
    seen_ids = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        prompt_id = record.get("id")
        prompt = record.get("text")
        category = record.get("category")
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen_ids:
            raise ValueError(f"invalid or duplicate prompt id on line {line_number}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"empty or invalid prompt text on line {line_number}")
        if category is not None and not isinstance(category, str):
            raise ValueError(f"invalid prompt category on line {line_number}")
        seen_ids.add(prompt_id)
        prompts.append((prompt_id, prompt, category))
    if not prompts:
        raise ValueError(f"prompt set is empty: {prompts_path}")
    return prompts, hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument(
        "--training-tokens",
        type=int,
        default=DEFAULT_TRAINING_TOKENS,
        help="token budget used in each run directory",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=6400)
    parser.add_argument("--sample-repeats", type=int, default=1)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (
        args.training_tokens < 1
        or args.max_new_tokens < 1
        or args.temperature < 0
        or args.top_k < 0
        or args.sample_repeats < 1
        or args.no_repeat_ngram_size < 0
        or args.no_repeat_ngram_size == 1
        or args.no_repeat_ngram_size > MAX_EVAL_CONTEXT
    ):
        raise ValueError(
            "token count/repeats must be positive; decoding constraints cannot be negative"
        )

    data_dir = args.data_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    if args.manifest_file is None:
        manifest_path = data_dir / "wikitext103-manifest-8192.json"
    else:
        manifest_path = args.manifest_file.expanduser()
        if not manifest_path.is_absolute():
            manifest_path = data_dir / manifest_path
        manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer_path = data_dir / manifest["tokenizer"]
    tokenizer_hash = file_sha256(tokenizer_path)
    if tokenizer_hash != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer hash differs from the data manifest")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prompts, prompt_set_hash = load_prompts(args.prompts_file)

    output = args.output or run_root / "generated-samples.jsonl"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"sample output already exists: {output}; pass --overwrite to replace it")

    records = []
    for variant in args.variants:
        for seed in args.seeds:
            run_dir = run_root / variant / f"seed-{seed:04d}" / f"tokens-{args.training_tokens}"
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["variant"] != variant or summary["seed"] != seed:
                raise ValueError(f"run identity mismatch in {summary_path}")
            if int(summary["training_tokens"]) != args.training_tokens:
                raise ValueError(f"run token budget mismatch in {summary_path}")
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
            for prompt_index, (prompt_id, prompt, category) in enumerate(prompts):
                prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
                if not prompt_tokens or len(prompt_tokens) + args.max_new_tokens > int(summary["context"]):
                    raise ValueError(f"prompt/output exceeds model context: {prompt_id}")
                for repeat_index in range(args.sample_repeats):
                    rng_seed = args.sample_seed + seed * 100 + repeat_index * 10_000 + prompt_index
                    text, generated_token_ids = generate_continuation(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        rng=np.random.default_rng(rng_seed),
                    )
                    record = {
                        "variant": variant,
                        "training_seed": seed,
                        "training_tokens": summary["training_tokens"],
                        "checkpoint_sha256": checkpoint_hash,
                        "tokenizer_sha256": tokenizer_hash,
                        "prompt_set_sha256": prompt_set_hash,
                        "prompt_id": prompt_id,
                        "prompt_category": category,
                        "prompt": prompt,
                        "text": text,
                        "generated_tokens": len(generated_token_ids),
                        "generated_token_ids": generated_token_ids,
                        "sample_repeat": repeat_index,
                        "decode": {
                            "method": (
                                "greedy"
                                if args.temperature <= 0.0
                                else "top-k categorical sampling"
                            ),
                            "temperature": args.temperature,
                            "top_k": args.top_k,
                            "no_repeat_ngram_size": args.no_repeat_ngram_size,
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
