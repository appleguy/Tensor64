"""Build the matched story/control D640 instruction-CE pair from the frozen v2 supply.

The pair is two record files for sft_open.py. They differ only in the record
file: same tokenizer, parent, seed, LR schedule, batch, epochs and update count.
Story rows use the lead-blessed continuation shape (instruction + first
paragraph as masked user context, remaining body supervised); control rows are
the retained current-recipe instruction records, matched on the labels the
trainer actually sees (masked user tokens excluded), on the 64-token label
histogram and on the packed-window update count.

The frozen-v2 arm-summary counted whole story text (including the opening that
the instruction shape masks) against the control's supervised answer tokens, so
its own pair is not label matched after conversion.  This builder keeps the
frozen story rows and rematches the control from the same retained pool.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
from array import array
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    INSTRUCTION, MIN_ANSWER, MIN_OPENING,
)
from experiments.g2b_sft_design.sft_open import pack_documents, split
from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer, text_ids

SEQ_LEN = 512            # D640 window contract
BUCKET = 64
VAL_HOLDOUT = 0.05          # sft_open default, the parent's own split
BUCKET_TOLERANCE = 0.10     # max per-bucket count delta
LABEL_TOLERANCE = 0.01      # max total supervised-label delta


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
                            [[ "user", prompt], ["assistant", answer]], ids, ys, labels))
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


def window_stats(rows):
    docs = [dict(id=r["record_id"], group=r["pair_id"], x=list(r["x"]), y=list(r["y"]),
                 labels=r["labels"], tokens=r["tokens"]) for r in rows]
    packed, _ = pack_documents(docs, {}, SEQ_LEN, 2, "probe")
    train, val = split(packed, VAL_HOLDOUT)
    return dict(windows=len(packed), train=len(train), val=len(val),
                train_labels=sum(w["labels"] for w in train),
                train_positions=sum(w["tokens"] for w in train),
                labels=sum(w["labels"] for w in packed))


def updates(stats, batch, epochs):
    return epochs * (stats["train"] // batch)


def choose_control(stories, pool, batch, epochs, seed):
    target = collections.Counter(r["bucket"] for r in stories)
    story = window_stats(stories)
    want_updates = updates(story, batch, epochs)

    by_bucket = collections.defaultdict(list)
    for row in pool:
        by_bucket[row["bucket"]].append(row)
    # Long-prompt rows add packed tokens (windows/updates) without adding labels,
    # because the user prompt is masked; within a label bucket, sort by tokens.
    ordered = {b: sorted(rows, key=lambda r: (-r["tokens"], hashlib.sha256((seed + r["record_id"]).encode()).hexdigest()))
               for b, rows in by_bucket.items()}
    goals = {b: sum(r["labels"] for r in stories if r["bucket"] == b) for b in target}

    def pick_bucket(b, need):
        rows = ordered.get(b, [])
        take = min(need, len(rows))
        if not take:
            return [], []
        if take == len(rows):
            return rows, []
        sums = [sum(r["labels"] for r in rows[i:i + take]) for i in range(len(rows) - take + 1)]
        toks = [sum(r["tokens"] for r in rows[i:i + take]) for i in range(len(rows) - take + 1)]
        best = min(range(len(sums)), key=lambda i: (abs(sums[i] - goals[b]), -toks[i], rows[i]["record_id"]))
        return rows[best:best + take], rows[:best] + rows[best + take:]

    chosen, counters, spares, shortages = [], collections.Counter(), {}, {}
    for b, need in sorted(target.items()):
        picked, rest = pick_bucket(b, need)
        chosen.extend(picked)
        counters[b] = len(picked)
        spares[b] = rest
        if len(picked) < need:
            shortages[str(b)] = need - len(picked)

    def stats():
        return window_stats(chosen)

    def align_updates(limit=2000):
        for _ in range(limit):
            st = stats()
            u = updates(st, batch, epochs)
            if u == want_updates:
                return st
            if u < want_updates:
                pools = [b for b in sorted(target) if spares[b] and counters[b] < target[b] * (1 + BUCKET_TOLERANCE)]
                if not pools:
                    raise ValueError(f"no spare rows to reach {want_updates} updates (at {u})")
                b = max(pools, key=lambda x: (target[x] * (1 + BUCKET_TOLERANCE) - counters[x], -x))
                row = spares[b].pop(0)
                chosen.append(row)
                counters[b] += 1
            else:
                pools = [b for b in counters if counters[b] > target.get(b, 0) * (1 - BUCKET_TOLERANCE)]
                if not pools:
                    raise ValueError(f"cannot trim below {want_updates} updates (at {u})")
                b = max(pools, key=lambda x: (counters[x] - target.get(x, 0), x))
                idx = max((i for i, r in enumerate(chosen) if r["bucket"] == b), key=lambda i: chosen[i]["tokens"])
                chosen.pop(idx)
                counters[b] -= 1
        raise ValueError("update alignment did not converge")

    def best_swap(delta):
        best = None
        by_chosen = collections.defaultdict(list)
        for r in chosen:
            by_chosen[r["bucket"]].append(r)
        for b in sorted(by_chosen):
            sp = sorted(spares.get(b, ()), key=lambda r: r["labels"])
            if not sp:
                continue
            labels = [r["labels"] for r in sp]
            for a in by_chosen[b]:
                want = a["labels"] - delta
                i = bisect.bisect_left(labels, want)
                for j in (i - 1, i, i + 1):
                    if 0 <= j < len(sp):
                        c = sp[j]
                        gain = abs((a["labels"] - c["labels"]) - delta)
                        key = (gain, abs(a["tokens"] - c["tokens"]), a["record_id"])
                        if best is None or key < best[0]:
                            best = (key, a, c)
        return best

    def tune_labels(limit=300):
        story_train = story["train_labels"]
        for _ in range(limit):
            st = stats()
            delta = st["train_labels"] - story_train
            if abs(delta) <= 0.002 * story_train:
                return st
            pick = best_swap(delta)
            if pick is None:
                return st
            _, a, c = pick
            chosen.remove(a)
            spares[a["bucket"]].append(a)
            spares[c["bucket"]].remove(c)
            chosen.append(c)
        return stats()

    for _ in range(40):
        align_updates()
        st = tune_labels()
        if (updates(st, batch, epochs) == want_updates
                and abs(st["train_labels"] - story["train_labels"]) <= LABEL_TOLERANCE * story["train_labels"]):
            break
    else:
        raise ValueError(f"pair alignment did not converge: {stats()} story {story}")

    hist = collections.Counter(r["bucket"] for r in chosen)
    bucket_delta = {str(b): abs(hist.get(b, 0) - target[b]) / max(1, target[b])
                    for b in sorted(set(target) | set(hist))}
    delta_fraction = abs(st["train_labels"] - story["train_labels"]) / story["train_labels"]
    return chosen, dict(
        story_records=len(stories), control_records=len(chosen),
        story_labels=story["labels"], control_labels=st["labels"],
        story_train_labels=story["train_labels"], control_train_labels=st["train_labels"],
        label_delta_fraction=delta_fraction,
        story_windows=story, control_windows=st,
        story_updates=want_updates, control_updates=updates(st, batch, epochs),
        story_histogram={str(k): v for k, v in sorted(target.items())},
        control_histogram={str(k): v for k, v in sorted(hist.items())},
        bucket_delta_fraction=bucket_delta, shortages=shortages,
        within_1pct=delta_fraction <= LABEL_TOLERANCE,
        updates_equal=updates(st, batch, epochs) == want_updates,
        buckets_within_10pct=all(x <= BUCKET_TOLERANCE for x in bucket_delta.values()),
    )


def write_arm(path: Path, rows):
    with path.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in (
                "record_id", "pair_id", "source_family", "origin",
                "accepted_for_training", "completion_finished", "turns")},
                sort_keys=True, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--story", type=Path, required=True, help="frozen story-arm manifest jsonl")
    ap.add_argument("--control-pool", type=Path, required=True, help="retained current-recipe records.jsonl")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", default="D640-mixed-story-v2-20261119")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-story-rows", type=int, default=0, help="dry-run cap; 0 uses every eligible row")
    ap.add_argument("--tag", default="pair")
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    stories, story_excluded = story_rows(args.story, tok, args.max_story_rows)
    pool, pool_excluded = control_pool(args.control_pool, tok)
    chosen, match = choose_control(stories, pool, args.batch, args.epochs, args.seed)
    if not (match["within_1pct"] and match["updates_equal"] and match["buckets_within_10pct"]):
        raise SystemExit(f"mismatch: {json.dumps(match, sort_keys=True, default=str)}")
    args.out.mkdir(parents=True, exist_ok=True)
    story_path, control_path = args.out / "story-arm.jsonl", args.out / "control-arm.jsonl"
    write_arm(story_path, stories)
    write_arm(control_path, chosen)
    report = dict(
        tag=args.tag, seed=args.seed, batch=args.batch, epochs=args.epochs, seq_len=SEQ_LEN,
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
