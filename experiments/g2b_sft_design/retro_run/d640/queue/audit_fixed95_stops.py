#!/usr/bin/env python3
"""Audit fixed95 stop labels and EOS/control/template binding without model inference."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

# sft_panel imports torch; hide every GPU before importing it.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from experiments.g2b_sft_design import sft_open, sft_panel, templates


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("generated", "gate", "tokenizer", "train_log", "export_manifest"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    tok = templates.load_tokenizer(a.tokenizer)
    steps = [r for r in load(a.train_log) if "kd_pos" in r]
    if len(steps) != 8505 or any(r["kd_pos"] != 0 or r["kd_ce"] is not None for r in steps):
        raise ValueError("not the retained 8,505-step plain CE run")
    manifest = json.loads(a.export_manifest.read_text())
    checkpoint = "ea44c5f7cba743e170c2514ff1fe96d4de6fcfacefa652ad5205e2fba397df0f"
    if manifest["checkpoint_sha256"] != checkpoint or manifest["context"] != sft_open.SEQ:
        raise ValueError("export not bound to fixed95 checkpoint/context")
    token_sha = hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    if manifest["tokenizer_sha256"] != token_sha:
        raise ValueError("export tokenizer hash mismatch")
    gate = {r["id"] for r in load(a.gate)}
    rows = load(a.generated)
    ids = {r["id"] for r in rows}
    if not gate <= ids or len(ids) != len(rows) or len(gate) != 20 or len(ids) != 95:
        raise ValueError("invalid fixed95 or gate IDs")
    cohorts = {}
    for name, members in (("gate_labelled", gate), ("other", ids - gate)):
        counts = Counter()
        longest = 0
        for r in rows:
            if r["id"] not in members:
                continue
            turns = [("user", r["question"])]
            prompt = sft_panel.prompt_ids(tok, turns)
            # Check against the train-time formatter on a synthetic complete turn.
            train, labels = templates.chat(tok, turns + [("assistant", "Fixture.")])
            if train[:len(prompt)] != prompt or labels[-1] != templates.EOS:
                raise ValueError(f"prompt/template EOS fixture mismatch: {r['id']}")
            room = sft_open.SEQ - len(prompt)
            longest = max(longest, len(prompt))
            cap = min(room, r["cap"])
            if not 0 < r["n_tokens"] <= cap:
                raise ValueError(f"invalid context/token count: {r['id']}")
            stop = r["stop"]
            if stop == "cap":
                if r["n_tokens"] != cap:
                    raise ValueError(f"cap label conflicts with length: {r['id']}")
                stop = "context_or_tie_cap" if room <= r["cap"] else "answer_cap"
            elif stop not in {"eos", "eot"}:
                raise ValueError(f"unknown stop: {r['id']}")
            counts[stop] += 1
        cohorts[name] = {"items": len(members), "longest_prompt_tokens": longest,
                         **{k: counts[k] for k in ("answer_cap", "context_or_tie_cap", "eos", "eot")}}
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [*vars(a).values(), *[Path(m.__file__) for m in (sft_panel, sft_open, templates)]]}
    print(json.dumps({"checkpoint": checkpoint, "ce_updates_without_kd": len(steps),
                      "context": sft_open.SEQ, "eos": templates.EOS, "eot": templates.EOT,
                      "cohorts": cohorts, "scope": "saved stop labels and CPU template fixture; no generated token-ID trace or parity",
                      "sha256": files}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
