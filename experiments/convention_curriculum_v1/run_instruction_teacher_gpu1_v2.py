#!/usr/bin/env python3
"""Second-pass, production-aligned Tensor64 authoring/diagnostic comparison.

Improvements over v1:
- 2 records per source prompt rather than 8 (same sealed source packets).
- Publisher-supported Nemotron non-thinking mode.
- Ample thinking + visible-answer budget for reasoning-only LFM.
- More generous short-answer probe budget to avoid truncating thought before final.
- All original v1 receipts retained unchanged for protocol comparisons.
"""
import json
import pathlib

import run_instruction_teacher_gpu1_v1 as base

base.RESULTS = base.BASE / "results" / "20261030-v2"
base.PACKETS = base.BASE / "packets-2"
base.SEED = 20261030
model_name = "unknown"
original_run = base.run_model


def run_patched(model):
    global model_name
    model_name = model[0]
    original_run(model)


def request(messages, max_tokens, temp=0.4):
    authoring = max_tokens > 500
    if model_name.startswith("lfm25"):
        budget = 5100 if authoring else 1900
    else:
        budget = 2500 if authoring else 380
    payload = {
        "messages": messages,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 40,
        "seed": base.SEED,
        "max_tokens": budget,
        "stream": False,
    }
    if model_name.startswith("nemotron"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
    return base.http("/v1/chat/completions", payload, timeout=900)


def main():
    base.RESULTS.mkdir(parents=True, exist_ok=True)
    base.atomic(base.RESULTS / "PROTOCOL.json", {
        "schema": "t64-gpu1-instruct-v2",
        "parent_run": "20261030-v1",
        "files": {
            "source_packets": str(base.PACKETS),
            "probes": str(base.PROBES),
        },
        "changes": ["8 to 2 drafts per source request",
                    "nonthinking Nemotron publisher mode",
                    "reasoning-only LFM output up to 5100 tokens",
                    "probe output budgets sufficient for visible text"],
        "source_role": "train",
        "scores": "deterministic proxy, NOT held-out truth",
        "hardware": "physical GPU1 only",
        "no_cpu_offload": True,
    })
    base.main()


if __name__ == "__main__":
    base.run_model = run_patched
    base.do_request = request
    main()
