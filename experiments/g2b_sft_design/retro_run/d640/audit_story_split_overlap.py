"""Bounded, hash-pinned leakage check against evaluation texts for both D640 arms."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

from .bind_story_corpus_rows import read

NORMALIZATION = "NFKC/casefold plus Unicode alphanumeric runs (punctuation and underscores separate)"
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
MIN_PART_WORDS = 8


def words(text):
    return tuple(TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()))


def shingles(tokens, width):
    return {tokens[i:i + width] for i in range(len(tokens) - width + 1)}


def fields(row, key, panel):
    identity = row.get("id")
    work = row.get("work_id")
    if (not isinstance(identity, str) or not identity.strip() or
            not isinstance(work, str) or not work.strip()):
        raise ValueError(f"{key} requires nonblank id and canonical work_id")
    parts = row.get("parts") if panel else {"text": row.get("text")}
    if not isinstance(parts, dict) or not parts:
        raise ValueError(f"{key}:{identity} missing explicit text parts")
    parsed = {}
    for name, text in parts.items():
        if not isinstance(name, str) or not name or not isinstance(text, str) or not words(text):
            raise ValueError(f"{key}:{identity} invalid or blank text part")
        parsed[name] = words(text)
    if sum(map(len, parsed.values())) < MIN_PART_WORDS:
        raise ValueError(f"{key}:{identity} too short for meaningful overlap screening")
    return identity, work, parsed


def audit(story, control, panel):
    if not story or not control or not panel:
        raise ValueError("both train arms and the independent panel must be nonempty")
    index4, index8, works = defaultdict(set), defaultdict(set), defaultdict(set)
    totals, seen = {}, set()
    exact, boundary8 = defaultdict(set), defaultdict(set)
    for row in panel:
        eid, work, parts = fields(row, "panel", panel=True)
        if eid in seen:
            raise ValueError("duplicate panel ID")
        seen.add(eid)
        works[work].add(eid)
        if "prompt" in parts and "reference" in parts:
            prompt, reference = parts["prompt"], parts["reference"]
            # Score only actual boundary-spanning grams here; independent
            # prompt/reference matches remain separately indexed.
            for n in range(1, 8):
                if len(prompt) >= n and len(reference) >= 8 - n:
                    boundary8[prompt[-n:] + reference[:8 - n]].add(eid)
            exact[prompt + reference].add(eid)
        for name, part in parts.items():
            exact[part].add(eid)
            grams = shingles(part, 4)
            totals[(eid, name)] = len(grams)
            for gram in grams:
                index4[gram].add((eid, name))
            for gram in shingles(part, 8):
                index8[gram].add((eid, name))
    hits, counts = [], {}
    for arm, rows in (("story", story), ("control", control)):
        seen, data = set(), set()
        counts[arm] = len(rows)
        for row in rows:
            did, work, parts = fields(row, arm, panel=False)
            part = parts["text"]
            if did in seen or part in data:
                raise ValueError(f"{arm} contains duplicate IDs or normalized texts")
            seen.add(did)
            data.add(part)
            local = defaultdict(set)
            for eid in works[work]:
                local[eid].add("same_declared_work")
            for eid in exact.get(part, ()):
                local[eid].add("exact_normalized_eval_text")
            for gram in shingles(part, 8):
                for eid in boundary8.get(gram, ()):
                    local[eid].add("normalized_8_word_prompt_reference_boundary")
                for eid, _ in index8.get(gram, ()):
                    local[eid].add("normalized_8_word_span")
            shared = defaultdict(int)
            for gram in shingles(part, 4):
                for target in index4.get(gram, ()):
                    shared[target] += 1
            for (eid, name), n in shared.items():
                if n >= 4 and 2 * n >= totals[(eid, name)]:
                    local[eid].add("panel_part_4gram_containment_at_least_half")
            hits.extend(dict(arm=arm, train_id=did, eval_id=eid, reasons=sorted(reasons))
                        for eid, reasons in sorted(local.items()))
    return dict(normalization=NORMALIZATION, counts={**counts, "panel": len(panel)},
                panel_parts=len(totals), hits=hits, clean=not hits,
                scope="lexical and declared-work screen only; not semantic, pretraining or rights clearance")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("story", "control", "panel"):
        p.add_argument(f"--{key}", type=Path, required=True)
        p.add_argument(f"--{key}-sha", required=True)
    args = p.parse_args()
    keys = ("story", "control", "panel")
    pins = {key: getattr(args, f"{key}_sha") for key in keys}
    result = audit(*(read(getattr(args, key), pins[key]) for key in keys))
    print(json.dumps(dict(file_sha256=pins, **result), indent=2, sort_keys=True))
    return 0 if result["clean"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
