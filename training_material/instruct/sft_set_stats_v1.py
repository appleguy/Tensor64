#!/usr/bin/env python3
"""Counts by source, kept tokens and assistant-response LENGTH DISTRIBUTION (frozen 8192 tokenizer) of a screened SFT JSONL.
Length matters for the response-efficiency scorecard dimension (early-EOS at 16/32/64 tokens)."""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    by_src = collections.Counter(); lens_final, lens_all, dial_tok = [], [], []
    for p in a.jsonl:
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            by_src[r["source"].split("/")[0]] += 1
            ids = [len(tok.encode(m["content"]).ids) for m in r["messages"]]
            roles = [m["role"] for m in r["messages"]]
            asst = [n for n, ro in zip(ids, roles) if ro == "assistant"]
            lens_final.append(asst[-1]); lens_all.extend(asst); dial_tok.append(sum(ids))

    def pct(xs, q):
        xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
    out = {"dialogues": len(dial_tok), "by_source": dict(by_src), "approx_content_tokens_total": sum(dial_tok),
           "dialogue_tokens_p50_p90": [pct(dial_tok, .5), pct(dial_tok, .9)],
           "assistant_turn_tokens": {"p10": pct(lens_all, .1), "p50": pct(lens_all, .5), "p90": pct(lens_all, .9), "mean": round(statistics.mean(lens_all), 1)},
           "final_assistant_turn_tokens": {"p10": pct(lens_final, .1), "p50": pct(lens_final, .5), "p90": pct(lens_final, .9)},
           "fraction_all_assistant_turns_le": {str(b): round(sum(1 for n in lens_all if n <= b) / len(lens_all), 4) for b in (16, 32, 64, 128)},
           "fraction_dialogues_with_every_assistant_turn_le_64_tokens": None}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
