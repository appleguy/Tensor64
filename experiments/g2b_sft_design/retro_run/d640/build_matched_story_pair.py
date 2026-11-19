"""Build the matched story/control D640 instruction-CE arm pair from a frozen supply manifest.

Both arms are one instruction-CE record file for sft_open.py; they differ only in
the record file. Story rows become the lead's continuation shape (masked opening
paragraph, supervised answer); control rows are the retained current-recipe
instruction records. Control selection matches the story arm's *actual* trainer
labels (not the manifest's whole-body token count) within 1%, matches the
64-token label histogram, and is adjusted until both arms have the same number
of optimizer updates for the supplied batch/epochs.

No model, GPU or optimizer state is created here.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from array import array
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    INSTRUCTION, MIN_ANSWER, MIN_OPENING,
)
from experiments.g2b_sft_design.sft_open import SEQ, pack_documents, split
from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer, text_ids

BUCKET = 64
VAL_HOLDOUT = 0.05  # sft_open default: the parent's own split


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha16(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def visible(text) -> bool:
    import unicodedata
    if not isinstance(text, str):
        return False
    return any(not ch.isspace() and not unicodedata.category(ch).startswith("C") for ch in text)


def read_jsonl(path: Path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def shape(tok, turns) -> tuple[int, int, list[int], list[int]]:
    """Complete contiguous instruction CE: masked prefix, supervised answer + final EOS."""
    ids, labels = chat(tok, [tuple(t) for t in turns])
    first = labels.index(next(t for t in labels if t != IGNORE))
    if labels[-1] != EOS or IGNORE in labels[first:] or EOS in labels[first:-1]:
        raise ValueError("not complete contiguous instruction CE")
    return first, len(labels) - first - 1, ids, labels


def story_rows(path: Path, tok, limit: int = 0):
    rows, excluded, seen = [], collections.Counter(), set()
    for row in read_jsonl(path):
        text = row.get("text")
        if not isinstance(text, str):
            excluded["no_text"] += 1
            continue
        rid = f"story:{row.get('source_record_id') or row.get('id')}"
        if rid in seen:
            excluded["duplicate_id"] += 1
            continue
        seen.add(rid)
        opening, sep, answer = text.partition("\n\n")
        if not sep:
            excluded["no_paragraph_boundary"] += 1
            continue
        if len(text_ids(tok, opening)) < MIN_OPENING:
            excluded["opening_shorter_than_minimum"] += 1
            continue
        prompt = INSTRUCTION + opening
        try:
            first, labels, ids, ys = shape(tok, [("user", prompt), ("assistant", answer)])
        except ValueError:
            excluded["incomplete_or_over_context"] += 1
            continue
        if labels < MIN_ANSWER:
            excluded["answer_shorter_than_minimum"] += 1
            continue
        rows.append(_record(rid, rid, row.get("source"), row.get("origin") or
                            ("synthetic" if row.get("synthetic") else "human-pd"),
                            [["user", prompt], ["assistant", answer]], ids, ys, labels))
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("no story rows survived conversion")
    return rows, dict(excluded)


def control_pool(path: Path, tok):
    pool, excluded, seen = [], collections.Counter(), set()
    for row in read_jsonl(path):
        if row.get("accepted_for_training") is False or row.get("completion_finished") is False:
            excluded["not_accepted_or_unfinished"] += 1
            continue
        turns = row.get("turns")
        if (not turns or [role for role, _ in turns] != ["user", "assistant"]
                or not all(isinstance(t, str) and visible(t) and "<|t64_" not in t for _, t in turns)):
            excluded["wrong_shape_or_markup"] += 1
            continue
        group = row.get("pair_id") or row["record_id"]
        if sha16(group) % 1000 < VAL_HOLDOUT * 1000:
            excluded["retained_validation_split"] += 1  # keep the retention-proxy split unseen
            continue
        try:
            first, labels, ids, ys = shape(tok, turns)
        except ValueError:
            excluded["incomplete_or_over_context"] += 1
            continue
        if labels < MIN_ANSWER:
            excluded["answer_shorter_than_minimum"] += 1
            continue
        rid = row["record_id"]
        if rid in seen:
            excluded["duplicate_id"] += 1
            continue
        seen.add(rid)
        pool.append(_record(rid, group, row.get("source_family"), "current-recipe",
                            [list(t) for t in turns], ids, ys, labels))
    if not pool:
        raise ValueError("empty control pool")
    return pool, dict(excluded)


def _record(rid, group, family, origin, turns, ids, labels, n):
    return dict(record_id=rid, pair_id=group, source_family=family, origin=origin,
                turns=turns, x=array("h", ids), y=array("h", labels),
                tokens=len(ids), labels=n, bucket=n // BUCKET * BUCKET)


def window_stats(rows, left_len=2):
    docs = [dict(id=r["record_id"], group=r["pair_id"], x=list(r["x"]), y=list(r["y"]),
                 labels=r["labels"], tokens=r["tokens"]) for r in rows]
    packed, _ = pack_documents(docs, {}, SEQ, left_len, "probe")
    train, val = split(packed, VAL_HOLDOUT)
    return dict(windows=len(packed), train=len(train), val=len(val),
                train_labels=sum(w["labels"] for w in train),
                train_positions=sum(w["tokens"] for w in train),
                labels=sum(w["labels"] for w in packed))


def updates(stats, batch, epochs):
    return epochs * (stats["train"] // batch)


def choose_control(stories, pool, batch, epochs, seed):
    target = collections.Counter(r["bucket"] for r in stories)
    story_labels = sum(r["labels"] for r in stories)
    by_bucket = collections.defaultdict(list)
    for row in pool:
        by_bucket[row["bucket"]].append(row)
    ordered = {b: sorted(rows, key=lambda r: hashlib.sha256((seed + r["record_id"]).encode()).hexdigest())
               for b, rows in by_bucket.items()}
    chosen, shortages = [], {}
    for b, need in sorted(target.items()):
        rows = ordered.get(b, [])
        if len(rows) < need:
            shortages[b] = need - len(rows)
            continue
        goal = sum(r["labels"] for r in stories if r["bucket"] == b)
        sums = [sum(r["labels"] for r in rows[i:i + need]) for i in range(len(rows) - need + 1)]
        best = min(range(len(sums)), key=lambda i: (abs(sums[i] - goal), rows[i]["record_id"]))
        chosen.extend(rows[best:best + need])
    if shortages:
        raise ValueError(f"control bucket shortages: {shortages}")

    wanted = window_stats(stories)
    used = {r["record_id"] for r in chosen}
    spare = [r for b in sorted(ordered) for r in ordered[b] if r["record_id"] not in used]
    # One packed window is 512 stream tokens; step by whole rows, then fine-tune.
    step = 0
    stats = window_stats(chosen)
    while updates(stats, batch, epochs) != updates(wanted, batch, epochs):
        if step > 5000:
            raise ValueError("cannot align update count")
        step += 1
        delta = stats["train"] - wanted["train"]
        avg = max(1, sum(r["tokens"] for r in chosen) // max(1, len(chosen)))
        k = max(1, abs(delta) * batch // max(1, avg)) if delta != 0 else 1
        k = min(k, max(1, len(chosen) - 16), 64)
        if delta > 0:
            del chosen[len(chosen) - k:]          # trim from the deterministic tail
        elif spare:
            chosen.extend(spare[:k])
            spare = spare[k:]
        else:
            raise ValueError("no spare control rows to align updates")
        stats = window_stats(chosen)
    delta_fraction = abs(stats["train_labels"] - story_labels) / story_labels
    hist = collections.Counter(r["bucket"] for r in chosen)
    bucket_delta = {str(b): abs(hist.get(b, 0) - target[b]) / max(1, target[b])
                    for b in sorted(set(target) | set(hist))}
    return chosen, dict(
        story_labels=story_labels, control_labels=stats["train_labels"], label_delta_fraction=delta_fraction,
        story_windows=wanted, control_windows=stats,
        story_updates=updates(wanted, batch, epochs), control_updates=updates(stats, batch, epochs),
        story_histogram={str(k): v for k, v in sorted(target.items())},
        control_histogram={str(k): v for k, v in sorted(hist.items())},
        bucket_delta_fraction=bucket_delta, alignment_steps=step,
        within_1pct=delta_fraction <= 0.01, updates_equal=updates(wanted, batch, epochs) == updates(stats, batch, epochs),
        buckets_within_10pct=all(x <= 0.10 for x in bucket_delta.values()))


def write_arm(path: Path, rows):
    with path.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in (
                "record_id", "pair_id", "source_family", "origin",
                "accepted_for_training", "completion_finished", "turns")},
                sort_keys=True, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--story", type=Path, required=True)
    ap.add_argument("--control-pool", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", default="D640-matched-story-pair-v1")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-story-rows", type=int, default=0)
    ap.add_argument("--tag", default="pair")
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    stories, story_excluded = story_rows(args.story, tok, args.max_story_rows)
    pool, pool_excluded = control_pool(args.control_pool, tok)
    chosen, match = choose_control(stories, pool, args.batch, args.epochs, args.seed)
    if not (match["within_1pct"] and match["updates_equal"]):
        raise SystemExit(f"mismatch: {json.dumps(match, default=str)}")
    args.out.mkdir(parents=True, exist_ok=True)
    story_path, control_path = args.out / "story-arm.jsonl", args.out / "control-arm.jsonl"
    write_arm(story_path, stories)
    write_arm(control_path, chosen)
    report = dict(
        tag=args.tag, seed=args.seed, batch=args.batch, epochs=args.epochs, seq_len=SEQ,
        tokenizer=dict(path=str(args.tokenizer), sha256=sha256_file(args.tokenizer)),
        story=dict(manifest=str(args.story), manifest_sha256=sha256_file(args.story),
                   records=len(stories), records_file=str(story_path), records_sha256=sha256_file(story_path),
                   excluded=story_excluded, origins=dict(collections.Counter(r["origin"] for r in stories))),
        control=dict(pool=str(args.control_pool), pool_sha256=sha256_file(args.control_pool),
                     records=len(chosen), records_file=str(control_path), records_sha256=sha256_file(control_path),
                     excluded=pool_excluded, pool_eligible=len(pool)),
        match=match,
        shape=dict(instruction=INSTRUCTION, masked_prefixed_opening=True,
                   note="story labels are post-mask answer tokens; the opening is masked user context"),
    )
    (args.out / "pair-report.json").write_text(json.dumps(report, sort_keys=True, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("tag", "story", "control", "match")}, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
