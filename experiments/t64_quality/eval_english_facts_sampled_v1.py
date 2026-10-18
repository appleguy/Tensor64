#!/usr/bin/env python3
"""Sampled-decoding variant of the locked 48x128 English/facts evaluation (wrapper).

The shared eval (eval_english_facts_checkpoint_v2.py) supplies fixture, tokenizer, checkpoint, and receipt machinery. Decoding is SAMPLED, not greedy:
temperature 0.7, top-k 40, no top-p, no repetition penalty, per-prompt seed 1996+1000*i.
This wrapper reuses the shared fixture/tokenizer/checkpoint/receipt machinery and swaps only the
token-selection step: temperature 0.7, top-p 0.9, repetition penalty 1.1 (CTRL/HF style, applied to
prompt+generated tokens), same per-prompt seeds, same stop rules. Receipt records the variant.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import eval_english_facts_checkpoint_v2 as ev

VARIANT = "sampled_t0.7_topp0.9_rep1.1"


def select_next(logits, history, temperature, top_p, rep_penalty, generator):
    """logits: (1, V) raw; history: LongTensor of token ids seen so far (prompt+generated). Returns (1,1) id."""
    import torch
    import torch.nn.functional as F
    scores = logits.float().clone()
    if rep_penalty != 1.0 and history.numel():
        seen = torch.unique(history)
        s = scores[:, seen]
        scores[:, seen] = torch.where(s < 0, s * rep_penalty, s / rep_penalty)
    scores = scores / temperature
    sorted_scores, sorted_idx = torch.sort(scores, descending=True, dim=-1)
    probs = F.softmax(sorted_scores, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    drop = (cum - probs) >= top_p          # keep the smallest prefix whose mass reaches top_p (always >=1 token)
    sorted_scores = sorted_scores.masked_fill(drop, -float("inf"))
    choice = torch.multinomial(F.softmax(sorted_scores, dim=-1), 1, generator=generator)
    return sorted_idx.gather(-1, choice)


def make_generate(sample_temp, top_p, rep_penalty):
    def seeded_generate(model, tokenizer, prompt, device, seed, max_new_tokens, temperature=None, top_k=None):
        import torch
        input_ids = ev.prompt_token_ids(tokenizer, prompt)
        if not input_ids or len(input_ids) + max_new_tokens > 512:
            raise RuntimeError("Prompt + decode exceeds 512-token model limit")
        x = torch.tensor([input_ids], dtype=torch.long, device=device)
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        output_ids, stopped = [], "length"
        model.eval()
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                result = model(x)
                logits = result[0] if isinstance(result, tuple) else result
                nxt = select_next(logits[:, -1, :], x[0], sample_temp, top_p, rep_penalty, generator)
                token_id = int(nxt.item())
                if token_id == 0:
                    stopped = "eos"
                    break
                output_ids.append(token_id)
                if "\nUser:" in tokenizer.decode(output_ids[-12:], skip_special_tokens=False):
                    stopped = "next_user"
                    break
                x = torch.cat((x, nxt), dim=1)
        text = tokenizer.decode(output_ids, skip_special_tokens=True)
        if "\nUser:" in text:
            text = text.split("\nUser:", 1)[0]
        return text.strip(), output_ids, stopped
    return seeded_generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--engram-mute", action="store_true",
                    help="bypass the checkpoint's Engram branch for this evaluation only")
    ap.add_argument("--head-fp16", action="store_true",
                    help="use an FP16 output-head copy while retaining fake-quant input embeddings")
    a = ap.parse_args()
    # the shared validate_mode freezes temperature/top_k; pass its frozen values, then override generation
    a.temperature, a.top_k = 0.7, 40
    ev.seeded_generate = make_generate(a.sample_temperature, a.top_p, a.repetition_penalty)
    receipt = ev.run(a)
    path = a.outdir / "receipt.json"
    r = json.loads(path.read_text(encoding="utf-8"))
    r.update(temperature=a.sample_temperature, top_k=None, top_p=a.top_p, repetition_penalty=a.repetition_penalty,
             eval_variant=VARIANT, decoding_wrapper="eval_english_facts_sampled_v1.py")
    path.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    main()
