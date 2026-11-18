"""Pair whole D640 raw documents by exact tokenizer length, never by truncation."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.templates import document, load_tokenizer

from .audit_story_split_overlap import words
from .bind_story_corpus_rows import read
from .inventory_story_editions import TOKENIZER
from .audit_story_training_budget import BATCH, SEQ


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bucket(rows, tok):
    lengths = defaultdict(list)
    normalized, ids = set(), set()
    for row in rows:
        key, work, text = (row.get(field) for field in ("id", "work_id", "text"))
        if not all(isinstance(s, str) and s.strip() for s in (key, work, text)):
            raise ValueError("candidate needs ID, work ID and complete text")
        identity = words(text)
        if not identity or identity in normalized or key in ids:
            raise ValueError("duplicate candidate ID/normalized text or empty text")
        normalized.add(identity)
        ids.add(key)
        x, y = document(tok, text)
        if not 50 <= len(x) == len(y) <= SEQ or any(t < 9 for t in x[1:]):
            raise ValueError("candidate outside 50–512 positions or contains control IDs")
        text_sha = digest(text.encode("utf-8"))
        if row.get("record_id", text_sha) != text_sha:
            raise ValueError("candidate record digest disagrees with raw text")
        lengths[len(x)].append(dict(row, record_id=text_sha))
    if not ids:
        raise ValueError("empty candidate arm")
    return lengths, normalized


def match(story, control, tok):
    s, stext = bucket(story, tok)
    c, ctext = bucket(control, tok)
    if stext & ctext:
        raise ValueError("same normalized document appears in both arms")
    pairs = []
    # Exact-length matching maximal document count under this equality
    # constraint. Use content digest for tie breaking, not source file order.
    for length in sorted(s.keys() & c.keys()):
        order = lambda row: row["record_id"]
        pairs.extend((length, a, b) for a, b in zip(sorted(s[length], key=order),
                                                   sorted(c[length], key=order)))
    # Avoid a monotonic-by-length packed stream, preserving identical
    # document-start offsets for both arms and deterministic provenance.
    pairs.sort(key=lambda p: digest((p[1]["record_id"] + p[2]["record_id"]).encode("ascii")))
    lengths = [n for n, _, _ in pairs]
    total = sum(lengths)
    positions = total + len(pairs)  # trainer appends one unsupervised EOS per doc
    cursor, interior = 0, 0
    for length in lengths:
        interior += int(cursor % SEQ != 0)
        cursor += length + 1
    # End-on-separator-only windows are dropped by the trainer.
    window_count = (positions + SEQ - 1) // SEQ - int(positions % SEQ == 1)
    return pairs, dict(
        story_candidates=len(story), control_candidates=len(control),
        matched_docs_per_arm=len(pairs), supervised_before_batch_drop=total,
        positions_before_window_exclusions=positions, nominal_windows=window_count,
        full_updates_per_epoch=window_count // BATCH,
        document_starts_inside_a_window=interior,
        length_order_sha256=digest(json.dumps(lengths, separators=(",", ":")).encode("ascii")),
        scope="exact document lengths/order only; no reset, rights, quality assessment or admission",
        training_authorized=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("story", "control"):
        p.add_argument(f"--{name}", type=Path, required=True)
        p.add_argument(f"--{name}-sha", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if digest(a.tokenizer.read_bytes()) != TOKENIZER:
        raise ValueError("wrong tokenizer")
    result, receipt = match(read(a.story, a.story_sha), read(a.control, a.control_sha),
                            load_tokenizer(a.tokenizer))
    if not receipt["full_updates_per_epoch"]:
        raise ValueError("not enough exact matching documents for even one batch")
    a.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    for arm, idx in (("story", 1), ("control", 2)):
        data = "".join(json.dumps(pair[idx], ensure_ascii=False, sort_keys=True) + "\n"
                       for pair in result).encode("utf-8")
        (a.out / (arm + ".jsonl")).write_bytes(data)
        receipt[arm + "_output_sha256"] = digest(data)
    receipt.update(story_input_sha256=a.story_sha, control_input_sha256=a.control_sha,
                   tokenizer_sha256=TOKENIZER)
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
