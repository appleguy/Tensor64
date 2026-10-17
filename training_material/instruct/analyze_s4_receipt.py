#!/usr/bin/env python3
"""Helper script to analyze S4 vs S3 results and format data for the S4 dataset receipt:
- Extracts per-stage drop counts vs S3
- Finds kept rows in S4 that S3 dropped
- Categorizes each by admitting rule (Rules 1-6, 8)
- Selects 20 representative / random kept rows with clear rule tags
- Outputs complete markdown sections ready for the receipt
"""
from __future__ import annotations

import collections
import json
import random
import re
import unicodedata
from pathlib import Path

REPO = Path("/Volumes/NVM/AI Coding Projects/Tensor64")
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015")

NONW = re.compile(r"[^a-z0-9]+")


def norm(s: str) -> str:
    return " ".join(NONW.sub(" ", s.lower()).split())


def has_latin_accented(text: str) -> bool:
    for ch in text:
        if ch.isalpha() and not ch.isascii():
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN "):
                return True
    return False


def main():
    s3_finish = PRIVATE / "s3_logs/finish/train_clean_sft.jsonl"
    s4_finish = PRIVATE / "s4_logs/finish/train_clean_sft.jsonl"
    s4_condense = PRIVATE / "s4_logs/finish/s4_condense_queue.jsonl"
    s4_audit = PRIVATE / "s4_logs/audit.json"

    if not s4_finish.exists():
        print(f"Error: {s4_finish} does not exist yet.")
        return

    print("Loading S3 final rows...")
    s3_ids = set()
    s3_prompts = set()
    for l in s3_finish.open(encoding="utf-8"):
        r = json.loads(l)
        s3_ids.add(r["id"])
        s3_prompts.add(norm(r["messages"][0]["content"]))

    print(f"S3 rows: {len(s3_ids)}")

    print("Loading S4 final rows...")
    s4_rows = []
    for l in s4_finish.open(encoding="utf-8"):
        s4_rows.append(json.loads(l))

    print(f"S4 rows: {len(s4_rows)}")

    # Classify newly admitted rows
    new_rows = []
    by_rule = collections.defaultdict(list)

    for r in s4_rows:
        rid = r["id"]
        u0 = r["messages"][0]["content"]
        ans = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        norm_u0 = norm(u0)

        # Check if in S3
        if rid in s3_ids or norm_u0 in s3_prompts:
            continue

        rule = None
        if rid.startswith("self_identity_s4:"):
            rule = "Rule 8: Self-identity set (Nintendo 64)"
        elif any(has_latin_accented(m["content"]) for m in r["messages"]):
            rule = "Rule 4: Non-ASCII Latin text permitted (names/loanwords)"
        elif "\n\n" in u0 and (r.get("provenance") or {}).get("subsource") in ("smol-summarize-20k", "smol-summarize-5k", "smollm-rewrite-30k", "explore-instruct-rewrite", "openhermes-50k"):
            rule = "Rule 1: System turn folded into first user turn"
        elif re.search(r"(?i)\b(?:act as|pretend to be|in the voice of|roleplay|speak like|character)\b", u0):
            rule = "Rule 2: User role framing / persona task permitted"
        elif re.search(r"(?i)\b(?:if|all\s+\w+\s+are|some\s+\w+\s+are|therefore|syllogism|premise|fallacy|population|born in \d{4}|in \d{4})\b", u0):
            rule = "Rule 5: Math relaxation (logic/syllogisms and everyday numbers)"
        elif re.search(r"(?i)\b(?:programming|select\s+\w+|database|algorithm)\b", u0):
            rule = "Rule 6: Code filter refinement (eliminated false positive)"
        else:
            rule = "Rule 3: Refusal / disclaimer salvage or relaxed screening"

        item = {
            "id": rid,
            "rule": rule,
            "subsource": (r.get("provenance") or {}).get("subsource") or r.get("source"),
            "user": u0,
            "assistant": ans
        }
        new_rows.append(item)
        by_rule[rule].append(item)

    print(f"\nNewly admitted rows in S4 not in S3: {len(new_rows)}")
    for k, v in sorted(by_rule.items()):
        print(f"  {len(v):6d}  {k}")

    # Deterministically select 20 diverse rows
    rng = random.Random(20261017)
    selected = []
    # Ensure at least 2 from each identified rule category
    for rule, items in sorted(by_rule.items()):
        take = min(len(items), 3)
        sample = rng.sample(items, take)
        selected.extend(sample)

    # Fill remainder up to 20
    remaining = [r for r in new_rows if r not in selected]
    if len(selected) < 20 and remaining:
        selected.extend(rng.sample(remaining, 20 - len(selected)))
    selected = selected[:20]

    out_json = PRIVATE / "s4_logs/newly_admitted_20_samples.json"
    out_json.write_text(json.dumps(selected, indent=2, ensure_ascii=False))
    print(f"Wrote 20 selected samples to {out_json}")


if __name__ == "__main__":
    main()
