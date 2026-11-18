"""Freeze short story openings before the pilot is scored; no references in prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import re

VALIDATION_SHA = "5804a16117639cb093fe01b8b860a5172829d91537cdd29bf0aed31569736f99"
STRICT_SENTENCE = re.compile(r"^[A-Z][^.?!\r\n:\"“”]{30,159}[.!?](?=\s+[A-Z])")


def build_panel(raw: bytes, expected_sha: str = VALIDATION_SHA, count: int = 24):
    def sha(data: bytes):
        return hashlib.sha256(data).hexdigest()

    if sha(raw) != expected_sha:
        raise ValueError("validation digest mismatch")
    candidates = {}
    seen_ids = set()
    for line in raw.splitlines():
        row = json.loads(line)
        text = row["text"]
        rid = sha(text.encode())
        if rid != row["record_id"] or rid in seen_ids:
            raise ValueError("invalid or duplicate validation identifier")
        seen_ids.add(rid)
        opening = STRICT_SENTENCE.match(text)
        if not opening or len(text) - opening.end() < 100:
            continue
        prompt = opening.group()
        key = " ".join(prompt.casefold().split())
        rank = sha(("d640-story-generation-v1:" + rid).encode())
        if key not in candidates or rank < candidates[key][0]:
            candidates[key] = (rank, {"id": "story-" + rid, "prompt": prompt})
    if count < 1 or len(candidates) < count:
        raise ValueError("insufficient distinct eligible openings")
    return [row for _, row in sorted(candidates.values())[:count]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation", type=Path)
    p.add_argument("prompts", type=Path)
    a = p.parse_args()
    out = build_panel(a.validation.read_bytes())
    with a.prompts.open("x", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
