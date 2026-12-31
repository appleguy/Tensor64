#!/usr/bin/env python3
"""Generate golden reference outputs for the published Haidass model.

Loads Haidass-2.0-146M-Instruct (float32, use_cache=False), tokenizes the
four prompts with add_special_tokens=False, generates greedily (32 new
tokens, stopping after token 36802 or an end token 0/36801), and captures
the full logits plus the 512-dim residual stream after each of the 31
layers at the last prompt token and the first 3 generated tokens.

Writes golden.json (prompt ids, generated ids, stop info) and golden.npz
(logits and per-layer residuals, keyed logits_{pi}_{k} and
resid_{pi}_{k}_{layer}, k=0 last prompt token, k>=1 generated token k).
"""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = (
    "/mnt/d/t64/hf/hub/models--DALabCommunity--Haidass-2.0-146M-Instruct/"
    "snapshots/860af548450cdbc4d5d7f90325a86b1dad95f53b"
)
OUT_DIR = "/mnt/d/t64/haidass-n64-20261230"
PROMPTS = [
    "What is the capital of France?",
    "Why is the sky blue?",
    "Write one sentence about a cat.",
    "How many legs does a spider have?",
]
MAX_NEW = 32
STOP_TOKENS = {0, 36801, 36802}


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True,
        dtype=torch.float32)
    model.eval()

    # Capture residual after each layer via hooks on HaidassBlock.
    captured = {}

    def make_hook(layer_idx):
        def hook(module, inputs, output):
            # output is (h, v_first, present)
            captured[layer_idx] = output[0][0, -1].detach().clone()
        return hook

    hooks = [model.model.layers[i].register_forward_hook(make_hook(i))
             for i in range(len(model.model.layers))]

    def forward_logits_and_resid(prefix):
        """Run one forward pass on prefix; return logits for the last
        position and the per-layer residual at the last position."""
        captured.clear()
        with torch.no_grad():
            out = model(torch.tensor([prefix], dtype=torch.long),
                        use_cache=False)
        logits = out.logits[0, -1].float().numpy()
        resid = np.stack([captured[i].numpy() for i in range(len(captured))])
        return logits, resid

    results = []
    npz_data = {}
    for pi, question in enumerate(PROMPTS):
        text = (f"< |im_start|>user\n{question}< |im_end|>\n"
                f"< |im_start|>assistant\n")
        prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
        # Greedy generation, one token at a time.
        generated = []
        prefix = list(prompt_ids)
        for _ in range(MAX_NEW):
            with torch.no_grad():
                out = model(torch.tensor([prefix], dtype=torch.long),
                            use_cache=False)
            nxt = int(torch.argmax(out.logits[0, -1]).item())
            generated.append(nxt)
            prefix.append(nxt)
            if nxt in STOP_TOKENS:
                break
        # Capture at last prompt token and first 3 generated tokens.
        captures = {}
        positions = []
        positions.append((0, list(prompt_ids)))  # last prompt token
        for k in range(1, min(3, len(generated)) + 1):
            positions.append((k, prompt_ids + generated[:k]))
        for k, pos_prefix in positions:
            logits, resid = forward_logits_and_resid(pos_prefix)
            npz_data[f"logits_{pi}_{k}"] = logits
            for layer in range(resid.shape[0]):
                npz_data[f"resid_{pi}_{k}_{layer}"] = resid[layer]
        results.append({
            "question": question,
            "prompt_ids": prompt_ids,
            "generated_ids": generated,
            "stopped_on": generated[-1] if generated else None,
            "num_generated": len(generated),
        })
        print(f"prompt {pi}: {len(prompt_ids)} prompt tokens, "
              f"{len(generated)} generated, stopped on {generated[-1] if generated else None}")

    for h in hooks:
        h.remove()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "golden.json"), "w") as f:
        json.dump({"model": "Haidass-2.0-146M-Instruct",
                   "revision": "860af548450cdbc4d5d7f90325a86b1dad95f53b",
                   "prompts": results}, f, indent=1)
    np.savez(os.path.join(OUT_DIR, "golden.npz"), **npz_data)
    print(f"wrote {OUT_DIR}/golden.json and golden.npz")


if __name__ == "__main__":
    main()
