#!/usr/bin/env python3
"""Compare prompt-boundary logits for two local MLX-LM Smol checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
EXPECTED_BF16_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prompts(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    prompts = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [item.get("id") for item in prompts]
    if not prompts or any(not isinstance(item, dict) for item in prompts):
        raise ValueError("prompt file is empty or contains a non-object record")
    if len(set(ids)) != len(ids) or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("prompt IDs must be nonempty and unique")
    if any(not isinstance(item.get("user_message"), str) for item in prompts):
        raise ValueError("every prompt needs a user_message")
    return prompts, hashlib.sha256(raw).hexdigest()


def log_softmax(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(values))
    shifted = values.astype(np.float64) - maximum
    return shifted - math.log(float(np.exp(shifted).sum()))


def prompt_logits(
    model, tokenizer, user_message: str, max_kv_size: int = 256
) -> tuple[list[int], np.ndarray]:
    tokens = [
        int(token)
        for token in tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            tokenize=True,
            add_generation_prompt=True,
        )
    ]
    # Match MLX-LM stream_generate's first-decode path: prefill all but the
    # final prompt token into a KV cache, then score that final token with the
    # populated cache. A full-sequence forward can choose a different top token
    # when logits are close due to changed kernels/rounding.
    cache = make_prompt_cache(model, max_kv_size=max_kv_size)
    if len(tokens) > 1:
        prefix_values = model(mx.array([tokens[:-1]]), cache=cache)
        mx.eval(prefix_values, *[entry.state for entry in cache])
    values = model(mx.array([[tokens[-1]]]), cache=cache)
    mx.eval(values)
    return tokens, np.asarray(values[0, -1, :].astype(mx.float32))


def evaluate(model, tokenizer, prompts: list[dict], expected_prompt_tokens: dict[str, list[int]] | None = None):
    records = []
    for item in prompts:
        tokens, logits = prompt_logits(model, tokenizer, item["user_message"])
        if expected_prompt_tokens is not None and tokens != expected_prompt_tokens[item["id"]]:
            raise ValueError(f"chat-template token IDs differ for {item['id']}")
        records.append((item["id"], tokens, logits))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model-dir", type=Path, required=True)
    parser.add_argument("--candidate-model-dir", type=Path, required=True)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    reference_dir = args.reference_model_dir.expanduser().resolve()
    candidate_dir = args.candidate_model_dir.expanduser().resolve()
    prompts_path = args.prompts_file.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    if output_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite logits-comparison outputs")

    prompts, prompt_sha256 = load_prompts(prompts_path)
    reference_weights = reference_dir / "model.safetensors"
    candidate_weights = candidate_dir / "model.safetensors"
    reference_sha256 = sha256_file(reference_weights)
    candidate_sha256 = sha256_file(candidate_weights)
    if reference_sha256 != EXPECTED_BF16_SHA256:
        raise ValueError("reference weights do not match the pinned official BF16 checkpoint")

    reference_model, reference_tokenizer = load(str(reference_dir), lazy=False)
    reference_records = evaluate(reference_model, reference_tokenizer, prompts)
    reference_by_id = {prompt_id: (tokens, logits) for prompt_id, tokens, logits in reference_records}
    del reference_model
    mx.clear_cache()

    candidate_model, candidate_tokenizer = load(str(candidate_dir), lazy=False)
    candidate_records = evaluate(
        candidate_model,
        candidate_tokenizer,
        prompts,
        expected_prompt_tokens={key: value[0] for key, value in reference_by_id.items()},
    )

    results = []
    for prompt_id, prompt_tokens, candidate_logits in candidate_records:
        reference_logits = reference_by_id[prompt_id][1]
        reference_logp = log_softmax(reference_logits)
        candidate_logp = log_softmax(candidate_logits)
        reference_prob = np.exp(reference_logp)
        reference_top1 = int(np.argmax(reference_logits))
        candidate_top1 = int(np.argmax(candidate_logits))
        results.append(
            {
                "prompt_id": prompt_id,
                "input_tokens": len(prompt_tokens),
                "reference_top1": reference_top1,
                "candidate_top1": candidate_top1,
                "top1_match": reference_top1 == candidate_top1,
                "kl_reference_to_candidate": float(
                    np.sum(reference_prob * (reference_logp - candidate_logp))
                ),
                "mean_abs_logit_error": float(np.mean(np.abs(candidate_logits - reference_logits))),
                "max_abs_logit_error": float(np.max(np.abs(candidate_logits - reference_logits))),
            }
        )

    kl_values = [item["kl_reference_to_candidate"] for item in results]
    mean_abs_values = [item["mean_abs_logit_error"] for item in results]
    max_abs_values = [item["max_abs_logit_error"] for item in results]
    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "reference": {"path": str(reference_dir), "weights_sha256": reference_sha256},
        "candidate": {"path": str(candidate_dir), "weights_sha256": candidate_sha256},
        "prompt_file": str(prompts_path),
        "prompt_file_sha256": prompt_sha256,
        "prompt_count": len(results),
        "reference_candidate_top1_matches": sum(item["top1_match"] for item in results),
        "mean_kl_reference_to_candidate": statistics.mean(kl_values),
        "median_kl_reference_to_candidate": statistics.median(kl_values),
        "max_kl_reference_to_candidate": max(kl_values),
        "mean_abs_logit_error_mean": statistics.mean(mean_abs_values),
        "max_abs_logit_error_max": max(max_abs_values),
        "records": results,
        "logit_path": "MLX-LM cached generation path: prefill all but the final prompt token, then score the final token with the KV cache; max_kv_size=256.",
        "interpretation": "Cached first-decode logits on MLX Metal; weights-only comparison, not N64 decoder parity or generation-quality approval.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in results),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
