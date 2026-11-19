"""Measure frozen-v2 arms after instruction masking and the trainer's split/pack."""
import argparse
import collections
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    INSTRUCTION, MIN_ANSWER, MIN_OPENING,
)
from experiments.g2b_sft_design.sft_open import pack_documents, split
from experiments.g2b_sft_design.templates import IGNORE, chat, load_tokenizer, text_ids


def measure(path, tokenizer, story):
    docs, excluded = [], collections.Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if story:
                opening, sep, answer = row["text"].partition("\n\n")
                if not sep or len(text_ids(tokenizer, opening)) < MIN_OPENING:
                    excluded["opening"] += 1
                    continue
                if len(text_ids(tokenizer, answer)) < MIN_ANSWER:
                    excluded["answer"] += 1
                    continue
                turns = [("user", INSTRUCTION + opening), ("assistant", answer)]
            else:
                turns = row["turns"]
            x, y = chat(tokenizer, turns)
            rid = str(row.get("source_record_id") or row["id"])
            # The proposed builder prefixes story IDs before the trainer's
            # group split. Hashing the unprefixed ID changes train membership.
            if story:
                rid = "story:" + rid
            group = row.get("pair_id") or rid
            docs.append(dict(id=rid, group=group, x=x, y=y,
                             labels=sum(v != IGNORE for v in y), tokens=len(x)))
    train, val = split(docs, 0.05)
    packed, _ = pack_documents(train, {}, 512, 2, "train")
    return dict(records=len(docs), excluded=dict(excluded), train_records=len(train),
                val_records=len(val), train_windows=len(packed),
                train_labels=sum(w["labels"] for w in packed),
                updates_batch4=len(packed) // 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("tokenizer", type=Path)
    args = ap.parse_args()
    tok = load_tokenizer(args.tokenizer)
    story = measure(args.directory / "story-arm-v2.jsonl", tok, True)
    control = measure(args.directory / "control-arm-v2.jsonl", tok, False)
    print(json.dumps(dict(story=story, control=control,
                          label_delta_fraction=abs(story["train_labels"] - control["train_labels"]) / story["train_labels"]), sort_keys=True))


if __name__ == "__main__":
    main()
