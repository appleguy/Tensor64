#!/usr/bin/env python3
"""Generate a fixed panel of story openings and prose prompts from a D640 checkpoint, for a human read.

Fresh-run coherence check (tensor64-lead, 2026-11-19). Each document is [BOS] + opening; generation runs
until EOS or --max-new tokens. Decoding uses the console's deterministic t75 rule (sft_panel.pick) by default,
so the text matches what the N64 would print for the same weights. Writes OUT.md (readable) and OUT.jsonl.

usage: sample_checkpoint_panel.py CKPT TOKENIZER OUT_PREFIX [--max-new 300] [--device cpu] [--sampler t75|greedy]
       [--prompts-jsonl heldout_ontopic_v1.jsonl]
"""
import argparse
import json
import time
from pathlib import Path

STORIES = [
    "Once upon a time, a little girl named Mia found a key under her bed.",
    "The old fisherman looked at the sky and knew a storm was coming.",
    "Tom wanted a dog more than anything, but his mother said no.",
    "On the first day of school, Ben could not find his classroom.",
    "A small bird fell out of its nest and landed in the garden.",
    "Lily and her brother built a boat out of boxes.",
    "The baker woke up early, but all the flour was gone.",
    "In a quiet village, there lived a boy who never told a lie.",
    "Grandpa gave Sam an old map with a red cross on it.",
    "The cat sat by the window every night, waiting for someone.",
    "When the lights went out, Anna heard a knock at the door.",
    "The king was sad because nobody in the castle could laugh.",
    "Max lost his favorite red ball in the park.",
    "It was snowing hard, and the bus was very late.",
    "The new girl in class did not say a word all morning.",
    "A farmer found a giant egg in his field one morning.",
    "Emma promised to look after her neighbor's garden for a week.",
    "The little robot did not know how to make friends.",
    "Jack and his dad went camping by the lake.",
    "There was once a tree that grew apples made of gold.",
]
PROSE = [
    "Bees are important for farms because",
    "The best way to learn to ride a bicycle is",
    "Long ago, people travelled across the sea in wooden ships.",
    "Rain forms when",
    "A good friend is someone who",
    "The city library opened in the spring.",
    "Mountains are cold at the top because",
    "My favorite season is autumn, because",
    "Dogs and cats are both popular pets, but",
    "The history of bread begins",
    "When you plant a seed, it needs",
    "The museum had a room full of old clocks.",
    "Owls can see in the dark because",
    "The town held a fair every summer.",
    "A volcano is a mountain that",
    "Learning a new language takes time, but",
    "The river flowed past the mill and into the valley.",
    "Healthy breakfast foods include",
    "The first trains were pulled by steam engines.",
    "Before a long trip, it is wise to",
]


def load_heldout(path):
    """Load a locked JSONL panel without falling back to the exposed 40 prompts."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = {"story", "explainer", "howto", "description"}
    if not rows or any(
        not isinstance(r, dict) or r.get("kind") not in kinds
        or not isinstance(r.get("prompt"), str) or not r["prompt"].isascii()
        or not r["prompt"].strip() or r.get("source_split") != "locked_test"
        or r.get("training_admission") is not False
        for r in rows
    ):
        raise ValueError("held-out panel must contain English/ASCII locked-test records")
    keys = [(r["kind"], r["prompt"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate held-out panel prompts")
    return keys


def pick(row, seen, sampler):
    """Console decoding (copy of experiments/g2b_sft_design/sft_panel.pick, t75_sampler.c)."""
    import torch
    if sampler == "greedy":
        return int(row.argmax())
    q = torch.round(row.float() * 64)
    f = torch.full_like(q, 130.0)
    m = torch.zeros_like(q, dtype=torch.bool)
    m[list(seen)] = True
    f = torch.where(m, torch.where(q > 0, torch.full_like(q, 100.0), torch.full_like(q, 169.0)), f)
    r = q * f
    return int((r == r.max()).nonzero()[0])  # ties to lowest index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out_prefix", type=Path)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sampler", choices=("t75", "greedy"), default="t75")
    ap.add_argument("--prompts-jsonl", type=Path, help="locked held-out prompts instead of exposed 40")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.t64cs_hybrid import build_model

    if args.threads:
        torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(str(args.tokenizer))
    bos, eos = tok.token_to_id("<|t64_bos|>"), tok.token_to_id("<|t64_eos|>")
    assert (bos, eos) == (0, 1), (bos, eos)
    pad = eos
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["arch_config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    step = ck.get("step")
    del ck
    model.to(args.device).eval()
    cfg = model.cfg
    left_len = max(2, max(cfg.engram_v2.get("orders", (2, 3))) - 1) if getattr(cfg, "engram_v2", None) else 2

    panel = load_heldout(args.prompts_jsonl) if args.prompts_jsonl else (
        [("story", t) for t in STORIES] + [("prose", t) for t in PROSE]
    )
    seqs = [[bos] + tok.encode(t, add_special_tokens=False).ids for _, t in panel]
    starts = [len(s) for s in seqs]
    stop = [None] * len(seqs)
    t0 = time.time()
    with torch.no_grad():
        for n in range(args.max_new):
            live = [i for i in range(len(seqs)) if stop[i] is None]
            if not live:
                break
            width = max(len(seqs[i]) for i in live)
            x = torch.tensor([seqs[i] + [pad] * (width - len(seqs[i])) for i in live], device=args.device)
            logits, _ = model(x, left_ctx=torch.full((len(live), left_len), pad, device=args.device))
            for j, i in enumerate(live):
                row = logits[j, len(seqs[i]) - 1].float()
                if not torch.isfinite(row).all():
                    raise ValueError("nonfinite logits")
                t = pick(row, set(seqs[i]), args.sampler)
                seqs[i].append(t)
                if t == eos:
                    stop[i] = "eos"
                elif n + 1 == args.max_new:
                    stop[i] = "cap"
    secs = time.time() - t0
    rows = []
    for (kind, prompt), s, st, why in zip(panel, seqs, starts, stop):
        gen = [t for t in s[st:] if t != eos]
        rows.append({"kind": kind, "prompt": prompt, "text": tok.decode(gen), "new_tokens": len(s) - st, "stop": why})
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{args.out_prefix}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ended = sum(r["stop"] == "eos" for r in rows if r["kind"] == "story")
    story_count = sum(kind == "story" for kind, _ in panel)
    with open(f"{args.out_prefix}.md", "w") as f:
        f.write(f"# Checkpoint step {step}: {len(rows)} samples, {args.sampler} decoding, up to {args.max_new} new tokens\n\n")
        f.write(f"Stories that ended on their own (EOS): {ended}/{story_count}. Generation took {secs:.0f} s on {args.device}.\n\n")
        for k, r in enumerate(rows, 1):
            f.write(f"## {k}. ({r['kind']}, {r['new_tokens']} tokens, {r['stop']})\n**{r['prompt']}** {r['text']}\n\n")
    print(json.dumps({"step": step, "stories_ended": ended, "secs": round(secs, 1), "out": f"{args.out_prefix}.md"}))


if __name__ == "__main__":
    main()
