#!/usr/bin/env python3
"""Rebuild the Alpaca instruct memmaps without refusals, AI self-reference and safety hedging.

A ~30M-parameter N64 model has no capacity to spare for policy behaviour, and
the "As an AI, I do not have..." voice directly contradicts the retro
assistant persona.  Examples are dropped (not rewritten) when the instruction
or response matches any pattern in REFUSAL_PATTERNS.

Writes a new data directory: filtered train/val instruct memmaps, plus hard
links (or copies) of the unchanged FineWeb/TinyStories memmaps and a copy of the tokenizer,
so `train_t64cs.py --data-dir <out>` works unchanged.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.tokenizer_data import encode_texts_to_file, get_instruction_text

REFUSAL_PATTERNS = {
    "ai_self_reference": r"\b(as an?|i am an?|i'm an?)\s+(ai|a\.i\.|artificial intelligence|(ai )?language model|ai assistant|virtual assistant|digital assistant|chatbot|machine)\b",
    "language_model": r"\b(my programming|my training data|my knowledge cutoff|openai|chatgpt)\b",
    "inability": r"\bi (cannot|can't|can not|am unable to|'m unable to|am not able to|'m not able to|do not have the ability|don't have the ability|lack the ability)\b",
    "no_personal": r"\bi (do not|don't) (have|possess) (personal|feelings|emotions|opinions|preferences|beliefs|access|the capability|the capacity|a physical)\b",
    "apology": r"\b(i'?m sorry|i am sorry|i apologi[sz]e|unfortunately, i)\b",
    "inappropriate": r"\b((it is|it's|it would be|would not be) (not )?(appropriate|inappropriate|unethical|irresponsible) (for me )?to|against (my|the) (guidelines|policy|policies))\b",
    "professional_disclaimer": r"\b(consult (with )?(a|your) (doctor|physician|medical|healthcare|licensed|qualified|financial|legal|professional)|seek (professional|medical) (help|advice)|this is not (medical|legal|financial) advice)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in REFUSAL_PATTERNS.items()}
# Refusals open the response; quoted text later in an answer ("I can't find the words") is content.
OPENING_ONLY = {"inability", "no_personal", "apology"}
OPENING_CHARS = 300


def refusal_hits(item: dict) -> list:
    out = item.get("output", "")
    text = f"{item.get('instruction', '')}\n{item.get('input', '')}\n{out}"
    return [k for k, rx in _COMPILED.items() if rx.search(out[:OPENING_CHARS] if k in OPENING_ONLY else text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src-data-dir", type=Path, required=True)
    ap.add_argument("--out-data-dir", type=Path, required=True)
    ap.add_argument("--train-target-tokens", type=int, default=25_060_237, help="Match the original instruct memmap size")
    ap.add_argument("--survey-only", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast

    train = load_dataset("yahma/alpaca-cleaned", split="train[:45000]")
    val = load_dataset("yahma/alpaca-cleaned", split="train[45000:]")
    stats = {}
    kept = {}
    for name, ds in (("train", train), ("val", val)):
        counts = collections.Counter()
        keep = []
        examples = collections.defaultdict(list)
        for ex in ds:
            hits = refusal_hits(ex)
            for h in hits:
                counts[h] += 1
                if len(examples[h]) < 3:
                    examples[h].append(ex["output"][:160])
            if not hits:
                keep.append(ex)
        kept[name] = keep
        stats[name] = {"total": len(ds), "kept": len(keep), "dropped": len(ds) - len(keep), "by_pattern": dict(counts), "examples": examples}
        print(f"[{name}] kept {len(keep):,}/{len(ds):,} (dropped {len(ds) - len(keep):,}) {dict(counts)}")
    if args.survey_only:
        print(json.dumps({k: v["examples"] for k, v in stats.items()}, indent=1)[:6000])
        return

    out = args.out_data_dir
    out.mkdir(parents=True, exist_ok=True)
    for f in ("train_fineweb.bin", "val_fineweb.bin", "train_tinystories.bin", "val_tinystories.bin"):
        if not (out / f).exists():
            try:
                os.link(args.src_data_dir / f, out / f)
            except OSError:  # e.g. exFAT scratch volumes
                shutil.copy2(args.src_data_dir / f, out / f)
    if not (out / "tokenizer").exists():
        shutil.copytree(args.src_data_dir / "tokenizer", out / "tokenizer")
    tok = PreTrainedTokenizerFast.from_pretrained(str(out / "tokenizer"))

    def cycle(items):
        while True:
            for ex in items:
                yield get_instruction_text(ex)

    n_train = encode_texts_to_file(cycle(kept["train"]), tok, out / "train_instruct.bin", target_tokens=args.train_target_tokens)
    n_val = encode_texts_to_file((get_instruction_text(ex) for ex in kept["val"]), tok, out / "val_instruct.bin")
    stats["tokens"] = {"train_instruct": n_train, "val_instruct": n_val}
    stats["patterns"] = REFUSAL_PATTERNS
    (out / "instruct_filter_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[+] {out}: train_instruct {n_train:,} tokens, val_instruct {n_val:,} tokens")


if __name__ == "__main__":
    main()
