"""Deterministic story-corpus overlap, control matching and freeze primitives."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict

BUCKET = 64
MIN_TOKENS = 50
MAX_TOKENS = 512
NGRAM = 8


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[\w]+(?:['’][\w]+)?", text, flags=re.UNICODE))


def shingles(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = canonical(text).split()
    return {tuple(words[i:i+n]) for i in range(max(0, len(words)-n+1))}


def bucket(tokens: int) -> int:
    if not MIN_TOKENS <= tokens <= MAX_TOKENS:
        raise ValueError("story length outside frozen 50-512 token range")
    return tokens // BUCKET * BUCKET


def overlap(candidate: str, audit_texts: list[str], n: int = NGRAM) -> bool:
    candidate_grams = shingles(candidate, n)
    return any(candidate_grams & shingles(text, n) for text in audit_texts)


def near_duplicate(a: set[tuple[str, ...]], b: set[tuple[str, ...]], threshold: float = .8) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= threshold


def deduplicate(rows: list[dict], audit_texts: list[str] = ()) -> tuple[list[dict], dict]:
    """Keep first source-order row; reject normalized exact/8-gram and audit overlaps."""
    kept, seen, report = [], [], Counter()
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            report["empty"] += 1
            continue
        grams = shingles(text)
        if not grams:
            report["too_short_for_8gram"] += 1
        elif any(near_duplicate(grams, prior) for prior in seen):
            report["within_source_or_cross_source_8gram_duplicate"] += 1
        elif any(grams & shingles(a) for a in audit_texts):
            report["evaluation_or_incumbent_overlap"] += 1
        else:
            seen.append(grams)
            kept.append(row)
            continue
        # report includes exact duplicates because every repeated normalized text
        # necessarily shares at least one 8-gram for eligible-length records.
    return kept, dict(report)


def histogram(rows: list[dict]) -> Counter:
    return Counter(bucket(int(row["tokens"])) for row in rows)


def match_control(stories: list[dict], controls: list[dict], seed: str) -> tuple[list[dict], dict]:
    """Stable bucket-wise sample with equal labels and row counts when feasible."""
    target = histogram(stories)
    pools: dict[int, list[dict]] = defaultdict(list)
    for row in controls:
        b = bucket(int(row["tokens"]))
        pools[b].append(row)
    chosen = []
    shortages = {}
    for b in sorted(target):
        # Stable hash ordering is reproducible across Python versions.
        pool = sorted(pools[b], key=lambda r: sha256((seed + str(r["id"])).encode()))
        need = target[b]
        if len(pool) < need:
            shortages[b] = need - len(pool)
        chosen.extend(pool[:need])
    h = histogram(chosen)
    story_labels = sum(int(r["tokens"]) for r in stories)
    control_labels = sum(int(r["tokens"]) for r in chosen)
    label_delta = abs(control_labels-story_labels) / max(story_labels, 1)
    return chosen, {"story_histogram": dict(sorted(target.items())),
                    "control_histogram": dict(sorted(h.items())),
                    "label_delta_fraction": label_delta,
                    "shortages": shortages,
                    "within_1pct": label_delta <= .01 and not shortages}


def manifest_bytes(rows: list[dict]) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":")) + "\n").encode("utf-8")
                    for row in rows)


def source_disjoint(train: list[dict], panel: list[dict]) -> bool:
    return not ({r["source"] for r in train} & {r["source"] for r in panel})
