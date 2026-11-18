"""Measure causal prompt visibility in the actual D640 SFT packing path."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.templates import (
    ASSISTANT, BOS, EOS, EOT, IGNORE, PAD, THINK_END, THINK_START, USER, load_tokenizer,
)


def positional_counts(docs, seq, left_len):
    totals = Counter()
    offset = 0
    for doc in docs:
        x, y = doc["x"], doc["y"]
        a = x.index(ASSISTANT)
        if not (a > 3 and x[:2] == [BOS, USER] and x[a-1] == EOT
                and len(x) == len(y) and y[-1] in (EOS, IGNORE)):
            raise ValueError("expected one nonempty instruction and final assistant turn")
        t_end = x.index(THINK_END) if x[a+1:a+2] == [THINK_START] else a
        totals["documents"] += 1
        affected = False
        for j, label in enumerate(y):
            if label == IGNORE:
                continue
            if j < a or (label == EOS) != (j == len(y) - 1):
                raise ValueError("unexpected assistant target or EOS placement")
            floor = ((offset + j) // seq) * seq - offset
            prompt = "full" if floor <= 2 else "partial" if floor < a-1 else "none"
            area = ("eos" if label == EOS else "delimiters" if label in (THINK_START, THINK_END)
                    else "think" if j < t_end else "answer")
            totals[f"{area}_user_{prompt}"] += 1
            totals["labels"] += 1
            totals["first_position_labels"] += (offset + j) % seq == 0
            totals["labels_with_prior_record_in_attention"] += floor < 0
            if prompt != "full":
                affected = True
                # left_ctx reaches Engram keys only; it is not attention context.
                totals["clipped_labels_with_any_user_in_engram_left"] += max(2, floor-left_len) < min(a-1, floor)
        totals["documents_with_clipped_user_for_any_label"] += affected
        offset += len(x) + 1
    return totals


def verify_packer(docs, seq, left_len, tag):
    counts = positional_counts(docs, seq, left_len)
    packed, _ = sft_open.pack_documents(docs, {}, seq, left_len, tag)
    xs = [item for d in docs for item in (*d["x"], EOS)]
    ys = [item for d in docs for item in (*d["y"], IGNORE)]
    starts = [i for i in range(0, len(xs), seq) if any(y != IGNORE for y in ys[i:i+seq])]
    labels = 0
    for w, i in zip(packed, starts, strict=True):
        x, y = xs[i:i+seq], ys[i:i+seq]
        history = xs[max(0, i-left_len):i]
        if (w["x"] != x + [PAD]*(seq-len(x)) or w["y"] != y + [IGNORE]*(seq-len(y))
                or w["left"] != [PAD]*(left_len-len(history)) + history):
            raise ValueError("reconstructed context diverges from trainer packer")
        labels += w["labels"]
    if labels != counts["labels"]:
        raise ValueError("reconstructed targets differ from trainer packer")
    return dict(counts, windows=len(packed), stream_positions=len(xs))


def next_fit_screen(docs, seq):
    """Order-preserving complete records, one boundary token between records.
    Counts fit only; no segmented attention or training implementation."""
    used = windows = oversize = kept_labels = skipped_labels = 0
    for d in docs:
        width = len(d["x"])
        labels = sum(y != IGNORE for y in d["y"])
        if width > seq:
            oversize += 1
            skipped_labels += labels
            continue
        kept_labels += labels
        if not used or used + 1 + width > seq:
            windows += 1
            used = width
        else:
            used += 1 + width
    if kept_labels + skipped_labels != sum(y != IGNORE for d in docs for y in d["y"]):
        raise ValueError("next-fit label accounting mismatch")
    return dict(windows=windows, oversize_docs_excluded_from_fit=oversize,
                oversize_labels_excluded_from_fit=skipped_labels, fit_labels=kept_labels)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def audit(records, tokenizer, holdout_frac):
    if not 0 < holdout_frac < 1:
        raise ValueError("holdout fraction must be between 0 and 1")
    docs = sft_open.load_documents(records, load_tokenizer(tokenizer), objective="instruction")
    train, val = sft_open.split(docs, holdout_frac)
    return dict(scope="archived candidate records; not historical checkpoint training lineage",
                records_sha256=digest(records), tokenizer_sha256=digest(tokenizer),
                packer_sha256=digest(Path(sft_open.__file__)),
                seq=512, engram_left_len=2, holdout_frac=holdout_frac,
                train=verify_packer(train, 512, 2, "train"),
                validation=verify_packer(val, 512, 2, "val"),
                next_fit_screen_train=next_fit_screen(train, 512),
                next_fit_screen_validation=next_fit_screen(val, 512))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--holdout-frac", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.records, args.tokenizer, args.holdout_frac), indent=2, sort_keys=True))
