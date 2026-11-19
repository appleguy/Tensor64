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
    kept, postings, gram_counts, report = [], defaultdict(list), [], Counter()
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            report["empty"] += 1
            continue
        grams = shingles(text)
        is_near_duplicate = False
        if not grams:
            report["too_short_for_8gram"] += 1
        else:
            shared = Counter(index for gram in grams for index in postings.get(gram, ()))
            is_near_duplicate = any(
                common / (len(grams) + gram_counts[index] - common) >= .8
                for index, common in shared.items())
        if grams and is_near_duplicate:
            report["within_source_or_cross_source_8gram_duplicate"] += 1
        elif any(grams & shingles(a) for a in audit_texts):
            report["evaluation_or_incumbent_overlap"] += 1
        else:
            if grams:
                index = len(gram_counts)
                gram_counts.append(len(grams))
                for gram in grams:
                    postings[gram].append(index)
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
    buckets = set(target) | set(h)
    bucket_deltas = {b: abs(h[b]-target[b]) / max(target[b], 1) for b in sorted(buckets)}
    return chosen, {"story_histogram": dict(sorted(target.items())),
                    "control_histogram": dict(sorted(h.items())),
                    "label_delta_fraction": label_delta,
                    "bucket_delta_fraction": bucket_deltas,
                    "shortages": shortages,
                    "within_1pct": label_delta <= .01 and not shortages,
                    "buckets_within_10pct": all(x <= .10 for x in bucket_deltas.values())}


ORIGINS = ("human-pd", "synthetic")


def validate_origin(rows: list[dict]) -> None:
    """Require an origin tag of human-pd or synthetic that agrees with synthetic bool."""
    for row in rows:
        origin = row.get("origin")
        if origin not in ORIGINS:
            raise ValueError(f"record origin must be one of {ORIGINS}")
        if bool(row.get("synthetic")) is not (origin == "synthetic"):
            raise ValueError("origin tag disagrees with the synthetic flag")


def mix_summary(rows: list[dict]) -> dict:
    """Per-origin row and supervised-token counts for the mixed arm."""
    out = {origin: {"rows": 0, "tokens": 0} for origin in ORIGINS}
    for row in rows:
        origin = row.get("origin")
        if origin not in out:
            raise ValueError(f"record origin must be one of {ORIGINS}")
        out[origin]["rows"] += 1
        out[origin]["tokens"] += int(row["supervised_tokens"])
    out["total"] = {key: sum(out[origin][key] for origin in ORIGINS) for key in ("rows", "tokens")}
    return out


def validate_provenance(rows: list[dict]) -> None:
    """Require row-level human/synthetic and exact source/licensing provenance."""
    for row in rows:
        if type(row.get("synthetic")) is not bool:
            raise ValueError("every record needs a boolean synthetic tag")
        if not all(isinstance(row.get(key), str) and row[key].strip() for key in
                   ("source", "edition", "license", "license_locator", "source_record_id")):
            raise ValueError("record lacks source, edition, license, locator or source ID")


def manifest_bytes(rows: list[dict]) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":")) + "\n").encode("utf-8")
                    for row in rows)


def source_disjoint(train: list[dict], panel: list[dict]) -> bool:
    return not ({r["source"] for r in train} & {r["source"] for r in panel})
