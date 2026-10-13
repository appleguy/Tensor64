#!/usr/bin/env python3
"""Read-only overlap probe: frozen 48 English/facts eval prompts vs raw source SFT.

Exact normalized first-user-prompt matches are decisive potential leakage.
Near-match results are heuristic candidate flags, never semantic certification.
No corpus is mutated and source dialogue text is not copied to the receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any

EXPECTED_EVAL_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
EXPECTED_SOURCE_SHA = "af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e"


def read_locked_fixture(path: Path) -> list[dict]:
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_EVAL_SHA:
        raise ValueError("Eval fixture did not match locked SHA")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(items) != 48 or any(x.get("training_admission") is not False for x in items):
        raise ValueError("Invalid 48-prompt heldout")
    return items

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "i", "me", "my", "your", "you", "is", "are",
         "do", "does", "what", "why", "how", "and", "or", "to", "of", "in",
         "on", "for", "with", "can", "please", "would", "could", "was", "were",
         "it", "this", "that", "which", "from", "did"}


def words(s: str) -> list[str]:
    return _WORD.findall(s.casefold())


def norm(s: str) -> str:
    return " ".join(words(s))


def similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def audit(source: Path, fixture: Path, *, top: int = 3) -> dict[str, Any]:
    if source.is_symlink() or not source.is_file():
        raise ValueError("SFT source must be an existing real file")
    prompts = read_locked_fixture(fixture)
    targets = []
    for item in prompts:
        n = norm(item["prompt"])
        targets.append((item["id"], n, set(words(n)) - _STOP))
    counters = [0] * len(targets)
    heaps: list[list[tuple[float, str]]] = [[] for _ in targets]
    exact_ids: list[list[str]] = [[] for _ in targets]
    total = first_user_count = 0
    input_hash = hashlib.sha256()
    with source.open("rb") as f:
        for line_bytes in f:
            input_hash.update(line_bytes)
            line = line_bytes.decode("utf-8")
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            messages = row.get("messages", [])
            first = next((m.get("content") for m in messages if m.get("role") == "user"), None)
            if not isinstance(first, str) or not first.strip():
                continue
            first_user_count += 1
            n = norm(first)
            h = hashlib.sha256(n.encode("utf-8")).hexdigest()
            t = set(words(n)) - _STOP
            for k, (id, required, tokens) in enumerate(targets):
                if n == required:
                    counters[k] += 1
                    exact_ids[k].append(h)
                # Cheap lexical candidate recall, not an exhaustive paraphrase search.
                if not tokens or len(t & tokens) < min(3, len(tokens)):
                    continue
                s = similarity(t, tokens)
                if s >= 0.45:
                    record = (round(s, 4), h)
                    if len(heaps[k]) < top:
                        heapq.heappush(heaps[k], record)
                    elif record > heaps[k][0]:
                        heapq.heapreplace(heaps[k], record)
    digest = input_hash.hexdigest()
    if digest != EXPECTED_SOURCE_SHA:
        raise RuntimeError("SFT raw input SHA changed: " + digest)
    per_prompt = [
        {"id": id, "exact_normalized_first_user_matches": counters[k],
         "exact_match_prompt_sha256": sorted(set(exact_ids[k])),
         "top_lexical_candidates": [
             {"jaccard": sc, "source_prompt_sha256": digest}
             for sc, digest in sorted(heaps[k], reverse=True)
         ]}
        for k, (id, _, _) in enumerate(targets)
    ]
    return {"schema": "t64-English-facts-SFT-overlap-audit-v1",
            "fixture_sha256": EXPECTED_EVAL_SHA,
            "source_file_sha256": digest,
            "source_path": str(source),
            "conversations_scanned": total,
            "first_user_prompts_scanned": first_user_count,
            "exact_overlap_prompt_count": sum(n > 0 for n in counters),
            "exact_overlap_source_rows": sum(counters),
            "full_semantic_overlap_certified": False,
            "lexical_candidates_are_heuristic": True,
            "rows": per_prompt}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()
    if args.receipt.exists():
        raise FileExistsError("Never overwrite previous audit receipts")
    result = audit(args.source, args.fixture)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
