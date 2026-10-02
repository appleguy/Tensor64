#!/usr/bin/env python3
"""Generate reproducible short continuations from a local MLX-LM checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prompts(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    prompts = []
    seen_ids = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt_id, prompt = item.get("id"), item.get("text")
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen_ids:
            raise ValueError(f"invalid or duplicate prompt id on line {line_number}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"empty prompt on line {line_number}")
        seen_ids.add(prompt_id)
        prompts.append(
            {
                "id": prompt_id,
                "text": prompt,
                "category": item.get("category"),
                "user_message": item.get("user_message", prompt),
            }
        )
    if not prompts:
        raise ValueError(f"prompt file is empty: {path}")
    return prompts, hashlib.sha256(raw).hexdigest()


def model_file_hashes(model_dir: Path) -> dict[str, str]:
    files = sorted(
        path
        for path in model_dir.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    return {str(path.relative_to(model_dir)): sha256(path) for path in files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--max-context", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-seed", type=int, default=6400)
    parser.add_argument("--training-seed-offset", type=int, default=42)
    parser.add_argument("--sample-repeats", type=int, default=2)
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="format each user_message with the checkpoint tokenizer's official chat template",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_new_tokens < 1 or args.max_context < 1 or args.max_new_tokens >= args.max_context:
        raise ValueError("max-new-tokens must be positive and smaller than max-context")
    if args.temperature < 0 or args.top_k < 0 or args.sample_repeats < 1:
        raise ValueError("temperature/top-k cannot be negative and repeats must be positive")

    model_dir = args.model_dir.expanduser().resolve()
    prompts_path = args.prompts_file.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists: {output}; pass --overwrite to replace it")

    prompts, prompt_hash = load_prompts(prompts_path)
    weights = model_file_hashes(model_dir)
    model, tokenizer = load(str(model_dir), lazy=False)
    sampler = make_sampler(temp=args.temperature, top_k=args.top_k)

    records = []
    for prompt_index, prompt_item in enumerate(prompts):
        for repeat_index in range(args.sample_repeats):
            sample_seed = (
                args.sample_seed
                + args.training_seed_offset * 100
                + repeat_index * 10_000
                + prompt_index
            )
            mx.random.seed(sample_seed)
            if args.chat_template:
                prompt_tokens = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_item["user_message"]}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                prompt_tokens = [int(token) for token in prompt_tokens]
            else:
                prompt_tokens = prompt_item["text"]
            prompt_token_count = (
                len(prompt_tokens)
                if isinstance(prompt_tokens, list)
                else len(tokenizer.encode(prompt_tokens, add_special_tokens=True))
            )
            responses = list(
                stream_generate(
                    model,
                    tokenizer,
                    prompt_tokens,
                    max_tokens=args.max_new_tokens,
                    sampler=sampler,
                    max_kv_size=args.max_context,
                )
            )
            generated_ids = [
                int(response.token.item())
                if hasattr(response.token, "item")
                else int(response.token)
                for response in responses
            ]
            continuation = "".join(response.text for response in responses)
            final_response = responses[-1] if responses else None
            display_separator = ""
            if (
                prompt_item["text"]
                and continuation
                and not prompt_item["text"][-1].isspace()
                and not continuation[0].isspace()
                and continuation[0].isalnum()
            ):
                display_separator = " "
            record = {
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "model_files_sha256": weights,
                "prompt_set_sha256": prompt_hash,
                "prompt_id": prompt_item["id"],
                "prompt_category": prompt_item["category"],
                "prompt": prompt_item["text"],
                "user_message": prompt_item["user_message"],
                "chat_template_applied": args.chat_template,
                "input_prompt_tokens": prompt_token_count,
                "text": prompt_item["text"] + display_separator + continuation,
                "continuation": continuation,
                "generated_tokens": len(generated_ids),
                "generated_token_ids": generated_ids,
                "sample_repeat": repeat_index,
                "decode": {
                    "method": (
                        "MLX-LM greedy argmax"
                        if args.temperature == 0
                        else "MLX-LM categorical sampling"
                    ),
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "max_context": args.max_context,
                    "sampling_seed": sample_seed,
                },
                "host_generation_tokens_per_second": (
                    getattr(final_response, "generation_tps", None)
                    if final_response is not None
                    else None
                ),
                "host_peak_memory_gb": (
                    getattr(final_response, "peak_memory", None)
                    if final_response is not None
                    else None
                ),
            }
            records.append(record)
            print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Wrote {len(records)} samples to {output}")


if __name__ == "__main__":
    main()
