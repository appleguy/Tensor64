#!/usr/bin/env python3
"""Select reproducible short validation-story openings for blind continuation evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


DEFAULT_DATA_DIR = Path("eval_outputs/datasets/tinystories-8k")
DEFAULT_OUTPUT = Path("experiments/miniature/prompts/tinystories-validation-openings-v1.jsonl")
DEFAULT_COUNT = 50
DEFAULT_SEED = 20261001
MAX_WORDS = 16
MAX_TOKENS_WITH_OUTPUT = 128
OUTPUT_TOKENS = 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_words(story: str, limit: int) -> str:
    words = story.strip().split()
    return " ".join(words[:limit])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        raise ValueError("count must be positive and seed nonnegative")

    data_dir = args.data_dir.expanduser().resolve()
    manifest_path = args.manifest_file or data_dir / "tinystories-manifest-8192.json"
    if not manifest_path.is_absolute():
        manifest_path = data_dir / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "roneneldan/TinyStories":
        raise ValueError("unexpected dataset in manifest")
    valid = manifest["splits"]["valid"]
    tokenizer_path = data_dir / manifest["tokenizer"]
    if sha256(tokenizer_path) != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer hash differs from manifest")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    source_root = data_dir / "source" / "roneneldan-TinyStories" / manifest[
        "dataset_revision"
    ]
    source_files = valid["source_files"]
    if len(source_files) != 1:
        raise ValueError("expected the pinned TinyStories validation split in one shard")
    source = source_root / source_files[0]["path"]
    if sha256(source) != source_files[0]["sha256"]:
        raise ValueError("validation Parquet hash differs from manifest")

    table = pq.read_table(source, columns=["text"])
    stories = table.column(0).to_pylist()
    if len(stories) != valid["row_count"]:
        raise ValueError("validation row count differs from manifest")

    rng = np.random.default_rng(args.seed)
    candidate_rows = rng.permutation(len(stories))
    prompts: list[dict] = []
    seen_text = set()
    for row_index in candidate_rows:
        story = "" if stories[int(row_index)] is None else str(stories[int(row_index)])
        text = first_words(story, MAX_WORDS)
        word_count = len(text.split())
        if word_count < 3 or text in seen_text:
            continue
        prompt_ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not prompt_ids or len(prompt_ids) + OUTPUT_TOKENS > MAX_TOKENS_WITH_OUTPUT:
            continue
        story_hash = hashlib.sha256(story.encode("utf-8")).hexdigest()
        prompts.append(
            {
                "id": f"tinystories_valid_{int(row_index):05d}",
                "category": "tinystories-validation-opening",
                "text": text,
                "source_split": "validation",
                "source_row_index": int(row_index),
                "source_story_sha256": story_hash,
                "opening_word_count": word_count,
                "prompt_token_count": len(prompt_ids),
                "max_new_tokens": OUTPUT_TOKENS,
            }
        )
        seen_text.add(text)
        if len(prompts) == args.count:
            break

    if len(prompts) != args.count:
        raise ValueError(f"selected only {len(prompts)} valid unique prompts")
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(json.dumps(prompt, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(output_path),
                "sha256": sha256(output_path),
                "count": len(prompts),
                "seed": args.seed,
                "validation_manifest_sha256": sha256(manifest_path),
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "min_words": min(item["opening_word_count"] for item in prompts),
                "max_words": max(item["opening_word_count"] for item in prompts),
                "max_prompt_tokens": max(item["prompt_token_count"] for item in prompts),
                "max_new_tokens": OUTPUT_TOKENS,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
