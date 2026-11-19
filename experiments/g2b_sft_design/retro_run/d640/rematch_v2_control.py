"""Prepare the frozen-v2 story stream and inspect the frozen control pool.

The story is never filtered: paragraph splits use the existing continuation
template; otherwise a tokenizer boundary supplies a lossless opening split.
The current-recipe held-out group is excluded from control training.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    INSTRUCTION, MIN_ANSWER, MIN_OPENING,
)
from experiments.g2b_sft_design.sft_open import pack_documents, split
from experiments.g2b_sft_design.templates import IGNORE, chat, load_tokenizer, text_ids


def lines(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def split_story(text, tokenizer):
    opening, sep, answer = text.partition("\n\n")
    if (sep and len(text_ids(tokenizer, opening)) >= MIN_OPENING
            and len(text_ids(tokenizer, answer)) >= MIN_ANSWER):
        return opening + sep, answer, "paragraph"
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if len(encoding.ids) < MIN_OPENING + MIN_ANSWER:
        raise ValueError("frozen story too short for an opening and answer")
    # End the opening at a real byte/character offset: no text is invented or
    # removed.  Reserve at least MIN_ANSWER tokenizer positions for the answer.
    at = min(max(MIN_OPENING, len(encoding.ids) // 4), len(encoding.ids) - MIN_ANSWER)
    end = encoding.offsets[at - 1][1]
    if not 0 < end < len(text):
        raise ValueError("cannot split frozen story losslessly")
    return text[:end], text[end:], "token-boundary"


def row_document(row, tokenizer):
    ids, labels = chat(tokenizer, [tuple(t) for t in row["turns"]])
    return dict(id=row["record_id"], group=row["pair_id"], x=ids, y=labels,
                tokens=len(ids), labels=sum(v != IGNORE for v in labels))


def packed_stats(docs, batch):
    train, val = split(docs, 0.05)
    windows, _ = pack_documents(train, {}, 512, 2, "train")
    return dict(records=len(docs), train_records=len(train), val_records=len(val),
                train_labels=sum(w["labels"] for w in windows),
                train_positions=sum(w["tokens"] for w in windows),
                train_windows=len(windows), updates=len(windows) // batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frozen", type=Path)
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.tokenizer)
    controls = list(lines(args.frozen / "control-arm-v2.jsonl"))
    requested = {r["source_record_id"] for r in controls}
    original = {r["record_id"]: r for r in lines(args.incumbent)
                if r["record_id"] in requested}
    if len(original) != len(requested):
        raise ValueError("frozen control is not entirely in incumbent records")
    stories, modes = [], collections.Counter()
    for row in lines(args.frozen / "story-arm-v2.jsonl"):
        opening, answer, mode = split_story(row["text"], tokenizer)
        if opening + answer != row["text"]:
            raise ValueError("story text changed")
        rid = "story:" + row["source_record_id"]
        record = dict(record_id=rid, pair_id=rid,
                      turns=[["user", INSTRUCTION + opening], ["assistant", answer]])
        stories.append(row_document(record, tokenizer))
        modes[mode] += 1
    control_docs, all_control_docs, excluded = [], [], collections.Counter()
    for row in controls:
        source = original[row["source_record_id"]]
        if source["turns"] != row["turns"]:
            raise ValueError("frozen control differs from incumbent")
        group = source.get("pair_id") or source["record_id"]
        record = dict(record_id=source["record_id"], pair_id=group, turns=row["turns"])
        doc = row_document(record, tokenizer)
        all_control_docs.append(doc)
        if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 1000 < 50:
            excluded["incumbent_holdout"] += 1
            continue
        control_docs.append(doc)
    story = packed_stats(stories, args.batch)
    control = packed_stats(control_docs, args.batch)
    target = story["train_labels"]
    # Fractional upper bound on control positions obtainable at the label
    # budget, before histogram or indivisibility constraints.
    def bound(docs):
        ranked = sorted(docs, key=lambda r: -(r["tokens"] + 1) / r["labels"])
        budget, upper = target * 1.01, 0.0
        for doc in ranked:
            fraction = min(1.0, budget / doc["labels"])
            upper += fraction * (doc["tokens"] + 1)
            budget -= fraction * doc["labels"]
            if budget <= 0:
                break
        return upper
    print(json.dumps(dict(story=story, story_split_modes=modes, control=control,
                          control_excluded=excluded,
                          control_max_positions_bound=bound(control_docs),
                          all_control_max_positions_bound=bound(all_control_docs),
                          required_positions_lower_bound=story["updates"] * args.batch * 512 - 511),
                     sort_keys=True))


if __name__ == "__main__":
    main()
