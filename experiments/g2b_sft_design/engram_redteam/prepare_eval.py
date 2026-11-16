#!/usr/bin/env python3
"""Prepare exact P16 prompt tokens and admitted DCLM-edu DEV tokens. CPU only.

Run with the tokenizers-enabled Python interpreter. Data are read-only.
The chat template matches sft_panel.prompt_ids and cond_gap_nll.build_ids.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from experiments.g2b_sft_design.templates import (
    ASSISTANT, BOS, EOS, EOT, USER, load_tokenizer, text_ids,
)

SEQ = 256


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("heldout", "dev-json", "dev-bin", "tokenizer", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    tok = load_tokenizer(args.tokenizer)
    records = [json.loads(line) for line in args.heldout.read_text().splitlines() if line]
    heldout = []
    for r in records:
        prompt = [BOS, USER, *text_ids(tok, r["question"]), EOT, ASSISTANT]
        answer = text_ids(tok, r["answer"])[:max(0, SEQ - len(prompt) - 1)]
        ids = [*prompt, *answer, EOS]
        heldout.append(dict(id=r["id"], ids=ids, loss_start=len(prompt),
                            loss_len=len(answer), dataset=r.get("src", "heldout")))
    dev_bytes = args.dev_bin.read_bytes()
    dev_rows = [json.loads(line) for line in args.dev_json.read_text().splitlines() if line]
    dclm_all, dclm_eval = [], []
    chosen = set(random.Random(1996).sample(range(len(dev_rows)), min(48, len(dev_rows))))
    for i, r in enumerate(dev_rows):
        span = r["original_utf8"]
        buf = dev_bytes[span["offset"]:span["offset"] + span["length"]]
        assert len(buf) == span["length"]
        assert hashlib.sha256(buf).hexdigest() == r["sha256"], r["doc_id"]
        ids = [BOS, *text_ids(tok, buf.decode("utf8")), EOS]
        dclm_all.append(dict(id=r["doc_id"], ids=ids))
        if i in chosen:
            # A bounded, deterministic held-out causal-loss slice; no prompt truncation.
            sample = ids[:SEQ + 1]  # input length <=256; evaluate next-token labels.
            dclm_eval.append(dict(id=r["doc_id"], ids=sample, loss_start=1,
                                  loss_len=len(sample) - 1))
    payload = dict(
        schema="engram-redteam-prepared-v1",
        sources={str(p): digest(p) for p in (args.heldout, args.dev_json,
                                              args.dev_bin, args.tokenizer)},
        tokenizer_sha256=digest(args.tokenizer),
        heldout200=heldout, dclm_dev_rows=dclm_all, dclm_dev_eval=dclm_eval,
    )
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps(dict(heldout_items=len(heldout), heldout_tokens=sum(len(x["ids"]) for x in heldout),
                          dev_docs=len(dclm_all), dev_tokens=sum(len(x["ids"]) for x in dclm_all),
                          dev_eval_docs=len(dclm_eval),
                          dev_eval_tokens=sum(len(x["ids"]) for x in dclm_eval),
                          tokenizer_sha256=payload["tokenizer_sha256"])), flush=True)


if __name__ == "__main__":
    main()
