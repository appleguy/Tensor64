"""Join a frozen, model-rated historical diagnostic to blinded archive labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

PACKET = "1d721ce34cf2d36004eed2bf1943933426d16b982974ec9e02f1e6d9c601719e"
KEY = "145a4f33670be1423b9bb4002f224ca8263ac1a8a77325cf8051c748d7d15623"
SAMPLE = "50b7f76fa0b1bdfa1cd6c4934376dd1da4060b0c7c6dd069119ea67c43e91c0f"
PREFIX = "retention-historical-01\0"
ARMS = ("archived", "greedy", "t75")
RATINGS = ("complete_correct", "core_only", "partial", "incorrect")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned_lines(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("historical artifact failed digest pin")
    return [json.loads(line) for line in data.splitlines()]


def sample(rows):
    rows = list(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["question"]].append(row)
    if (len(groups) != 60 or any(len(g) != 3 or len({r["reference"] for r in g}) != 1 for g in groups.values())
            or len({row["item_id"] for row in rows}) != 180):
        raise ValueError("expected 60 complete distinct historical triples")
    keep = sorted(groups, key=lambda q: sha((PREFIX + q).encode()))[:16]
    return [row for q in keep for row in groups[q]]


def joined_sample(rows, key, ratings):
    by_id = {row["item_id"]: row for row in key}
    scored = {row["item_id"]: row for row in ratings}
    selected = {row["item_id"] for row in rows}
    if (len(rows) != len(selected) or len(by_id) != len(key) or len(scored) != len(ratings)
            or set(scored) != selected or not selected <= set(by_id)):
        raise ValueError("ratings or keys not bound to the sampled item IDs")
    counts = {arm: Counter() for arm in ARMS}
    arms_by_prompt = defaultdict(set)
    prompt_ids = {}
    for row in rows:
        item_id = row["item_id"]
        entry, rating = by_id[item_id], scored[item_id]
        arm, question, pid = entry["arm"], row["question"], entry["prompt_id"]
        if (arm not in counts or arm in arms_by_prompt[question]
                or pid != prompt_ids.setdefault(question, pid)):
            raise ValueError("arm duplicates or prompt mismatch in sealed key")
        if rating["grade"] not in RATINGS or not rating["reason"].strip():
            raise ValueError("invalid grade or missing rationale")
        counts[arm][rating["grade"]] += 1
        arms_by_prompt[question].add(arm)
    if (len(arms_by_prompt) != 16 or len(set(prompt_ids.values())) != 16
            or any(arms != set(ARMS) for arms in arms_by_prompt.values())):
        raise ValueError("sample has incomplete or non-distinct key triples")
    return {arm: {grade: counts[arm][grade] for grade in RATINGS} for arm in ARMS}


def audit(archive, frozen_sample, ratings, ratings_sha):
    sample_rows = pinned_lines(frozen_sample, SAMPLE)
    if sample(pinned_lines(archive / "review/items.jsonl", PACKET)) != sample_rows:
        raise ValueError("frozen sample is not the declared subset")
    # Pin/read ratings before unsealing archive identity.
    judgments = pinned_lines(ratings, ratings_sha)
    key = pinned_lines(archive / "sealed/mapping.jsonl", KEY)
    return dict(packet_sha256=PACKET, key_sha256=KEY, sample_sha256=SAMPLE,
                ratings_sha256=ratings_sha, prompts=16, answers=48,
                by_arm=joined_sample(sample_rows, key, judgments),
                scope="Single model reader blinded to archived conditions; exposed fixed95 subset, flexible wording, not a retention gate")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "sample", "ratings"):
        cli.add_argument(name, type=Path)
    cli.add_argument("ratings_sha")
    a = cli.parse_args()
    print(json.dumps(audit(a.archive, a.sample, a.ratings, a.ratings_sha), indent=2, sort_keys=True))
