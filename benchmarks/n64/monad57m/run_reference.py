#!/usr/bin/env python3
"""Run the published Monad checkpoint as a deterministic FP32 CPU oracle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_CHECKPOINT = Path("/Volumes/NVM/Tensor64-Private/working/monad57m")
PROMPT = "Who are you?"
EXPECTED = {
    "num_hidden_layers": 64,
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 768,
    "head_dim": 64,
    "max_position_embeddings": 2048,
    "rope_theta": 10000,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": True,
    "vocab_size": 8192,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args(argv)
    if not 1 <= args.tokens <= 2048:
        parser.error("--tokens must be between 1 and 2048")

    config = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    for key, value in EXPECTED.items():
        if config.get(key) != value:
            raise ValueError(f"checkpoint config {key}={config.get(key)!r}, expected {value!r}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True, local_files_only=True)
    chat_template = json.loads(
        (args.checkpoint / "chat_template.json").read_text(encoding="utf-8")
    )["chat_template"]
    tokenizer.chat_template = chat_template
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    )
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError(f"unexpected prompt token shape: {tuple(input_ids.shape)}")

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    if model.config.tie_word_embeddings is not True:
        raise ValueError("checkpoint LM head is not tied to token embeddings")

    generated: list[int] = []
    cache = None
    current = input_ids
    with torch.inference_mode():
        for _ in range(args.tokens):
            result = model(input_ids=current, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            token = int(result.logits[0, -1].argmax().item())
            generated.append(token)
            current = torch.tensor([[token]], dtype=torch.long)

    args.out.mkdir(parents=True, exist_ok=True)
    prompt_ids = input_ids[0].tolist()
    (args.out / "prompt_tokens.txt").write_text(
        " ".join(str(token) for token in prompt_ids) + "\n", encoding="utf-8"
    )
    (args.out / "fp32_expected.json").write_text(
        json.dumps(
            {
                "source": "PleIAs/Monad",
                "revision": "d8fce6b01ee5c5575bf00a74f6e6463ab5796112",
                "dtype": "fp32 CPU (weights converted from published BF16 safetensors)",
                "prompt": PROMPT,
                "chat_template": chat_template,
                "prompt_token_ids": prompt_ids,
                "generated_token_ids": generated,
                "generated_text": tokenizer.decode(generated, skip_special_tokens=False),
                "tokens": args.tokens,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"FP32 CPU reference: prompt_tokens={len(prompt_ids)} generated={len(generated)} "
        f"first_ids={generated[:8]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
