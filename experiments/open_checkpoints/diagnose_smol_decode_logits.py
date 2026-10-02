#!/usr/bin/env python3
"""Compare prompt-boundary forward argmax with MLX-LM's first decode token."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler


DEFAULT_PROMPT_IDS = ["proposal_9w", "interview_10w", "orchard_10w", "containers_12w"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-ids", nargs="+", default=DEFAULT_PROMPT_IDS)
    parser.add_argument("--max-context", type=int, default=256)
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    prompts_path = args.prompts_file.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(output_path)

    prompts = {
        item["id"]: item
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for item in [json.loads(line)]
    }
    missing = [prompt_id for prompt_id in args.prompt_ids if prompt_id not in prompts]
    if missing:
        raise ValueError(f"unknown prompt IDs: {missing}")

    model, tokenizer = load(str(model_dir), lazy=False)
    sampler = make_sampler(temp=0.0, top_k=0)
    results = []
    for prompt_id in args.prompt_ids:
        item = prompts[prompt_id]
        prompt_tokens = [
            int(token)
            for token in tokenizer.apply_chat_template(
                [{"role": "user", "content": item["user_message"]}],
                tokenize=True,
                add_generation_prompt=True,
            )
        ]

        logits = model(mx.array([prompt_tokens]))
        mx.eval(logits)
        last_logits = np.asarray(logits[0, -1, :].astype(mx.float32))
        top_ids = np.argsort(last_logits)[-5:][::-1]
        direct_argmax = int(top_ids[0])

        # Mirror MLX-LM's generate_step prompt path: cache every prompt token
        # except the final token, then score that final token incrementally.
        cache = make_prompt_cache(model, max_kv_size=args.max_context)
        if len(prompt_tokens) > 1:
            prefix_logits = model(mx.array([prompt_tokens[:-1]]), cache=cache)
            mx.eval(prefix_logits, *[entry.state for entry in cache])
        cached_logits = model(mx.array([[prompt_tokens[-1]]]), cache=cache)
        mx.eval(cached_logits)
        cached_last_logits = np.asarray(cached_logits[0, -1, :].astype(mx.float32))
        cached_argmax = int(np.argmax(cached_last_logits))

        first = next(
            stream_generate(
                model,
                tokenizer,
                prompt_tokens,
                max_tokens=1,
                sampler=sampler,
                max_kv_size=args.max_context,
            )
        )
        first_stream_token = int(first.token.item()) if hasattr(first.token, "item") else int(first.token)

        record = {
            "model_dir": str(model_dir),
            "prompt_id": prompt_id,
            "input_tokens": len(prompt_tokens),
            "direct_forward_argmax": direct_argmax,
            "cached_prefill_argmax": cached_argmax,
            "stream_generate_first_token": first_stream_token,
            "direct_matches_cached": direct_argmax == cached_argmax,
            "cached_matches_stream": cached_argmax == first_stream_token,
            "cached_top1_logit": float(cached_last_logits[cached_argmax]),
            "cached_logit_at_stream_token": float(cached_last_logits[first_stream_token]),
            "top5_direct_ids": [int(token) for token in top_ids],
            "top5_direct_logits": [float(last_logits[token]) for token in top_ids],
            "stream_response_text": first.text,
            "stream_finish_reason": first.finish_reason,
        }
        results.append(record)
        print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in results),
        encoding="utf-8",
    )
    matches = sum(record["cached_matches_stream"] for record in results)
    direct_matches = sum(record["direct_matches_cached"] for record in results)
    print(f"Full-forward matches cached path {direct_matches}/{len(results)}")
    print(f"Matched {matches}/{len(results)}; wrote {output_path}")


if __name__ == "__main__":
    main()
