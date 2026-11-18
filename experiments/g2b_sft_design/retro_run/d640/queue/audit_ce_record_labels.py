#!/usr/bin/env python3
"""Count EOS and instruction exposure in the retained 23b CE input without training."""
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from experiments.g2b_sft_design import sft_open as s
from experiments.g2b_sft_design import templates as t


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    records, tokfile, log = map(Path, sys.argv[1:])
    tok = t.load_tokenizer(tokfile)
    with log.open() as f:
        meta = json.loads(f.readline())["meta"]
    if not meta["packed"] or meta["seq_len"] != 512:
        raise ValueError("unexpected training configuration")
    # Equivalent to pack_documents and split, but keep counters, not token windows.
    seq = meta["seq_len"]
    stats = Counter()
    splits = {"train": Counter(), "val": Counter()}
    positions = Counter()
    pending = {"train": Counter(), "val": Counter()}

    def append(dest, label):
        positions[dest] += 1
        if label != t.IGNORE:
            pending[dest]["labels"] += 1
            pending[dest]["eos"] += label == t.EOS
        if positions[dest] % seq == 0:
            flush(dest)

    def flush(dest):
        if pending[dest]["labels"]:
            splits[dest].update(pending[dest])
            splits[dest]["windows"] += 1
        pending[dest].clear()

    with records.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("accepted_for_training") is False:
                continue
            turns = r["turns"]
            if [role for role, _ in turns] != ["user", "assistant"]:
                raise ValueError("unexpected retained record shape")
            stats["records"] += 1
            stats["empty_user"] += not turns[0][1].strip()
            _, labels = t.chat(tok, turns)
            if labels[-1] != t.EOS or t.EOS in labels[:-1]:
                raise ValueError("unexpected EOS/control layout")
            if r.get("completion_finished") is False:
                labels[-1] = t.IGNORE
                stats["masked_terminal_eos"] += 1
            group = r.get("pair_id") or r["record_id"]
            dest = "val" if s.sha16(group) % 1000 < 20 else "train"
            for label in labels:
                append(dest, label)
            append(dest, t.IGNORE)
    for dest in splits:
        flush(dest)
    got = (stats["records"], splits["train"]["windows"], splits["val"]["windows"], splits["train"]["labels"])
    if got != tuple(meta[k] for k in ("records", "train", "val", "labels_train")):
        raise ValueError(f"packed replay disagrees with saved training meta: {got}")
    print(json.dumps({"record_counts": stats, "split_counts": splits, "positions_including_separators": positions,
                      "sha256": {p.name: digest(p) for p in (records, tokfile, log, Path(s.__file__), Path(t.__file__))},
                      "scope": "retained input and exact aggregate train-log match; no new inference"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
