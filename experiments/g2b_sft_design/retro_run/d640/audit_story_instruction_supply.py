"""Size exact complete single-turn D640 instruction matches without emitting training records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

from experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry import (
    RECORDS, SEQ, BATCH, pinned, packed_counts, visible,
)
from experiments.g2b_sft_design.retro_run.d640.inventory_story_editions import (
    BOOKS, TOKENIZER, sha, stories,
)
from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer, text_ids

INSTRUCTION = "Continue this story from the opening below. Keep its details consistent and finish the story.\n\n"
MIN_OPENING = 8
MIN_ANSWER = 24


def shape(tok, prompt, answer):
    if not all(isinstance(x, str) and visible(x) and "<|t64_" not in x for x in (prompt, answer)):
        raise ValueError("nonplain or empty text")
    _, y = chat(tok, [("user", prompt), ("assistant", answer)])
    nmask = y.index(next(t for t in y if t != IGNORE))
    if y[-1] != EOS or IGNORE in y[nmask:] or EOS in y[nmask:-1]:
        raise ValueError("not complete contiguous instruction CE")
    return nmask, len(y) - nmask - 1


def add_control(tok, rows):
    pool = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        turns = row["turns"]
        if (row.get("accepted_for_training") is False or row.get("completion_finished") is False
                or [role for role, _ in turns] != ["user", "assistant"]
                or not all(isinstance(s, str) and visible(s) and "<|t64_" not in s for _, s in turns)):
            continue
        group = row.get("pair_id") or row["record_id"]
        if int(sha(group.encode()), 16) % 1000 < 50:
            continue  # never turn the retained validation split into a control
        dims = shape(tok, turns[0][1], turns[1][1])
        if dims[1] >= MIN_ANSWER and sum(dims) + 1 <= SEQ:
            counts[row["source_family"]] += 1
            pool[dims][row["source_family"]] += 1
    return pool, counts


def size_openings(tok, rows, pool):
    supply = defaultdict(Counter)
    seen = set()
    counts = Counter()
    excluded = Counter()
    for edition, body in rows:
        digest = sha(body.encode())
        if digest in seen:
            excluded["exact_duplicate_body"] += 1
            continue
        seen.add(digest)
        opening, sep, answer = body.partition("\n\n")
        if not sep:
            excluded["no_paragraph_boundary"] += 1
            continue
        if len(text_ids(tok, opening)) < MIN_OPENING:
            excluded["opening_shorter_than_minimum"] += 1
            continue
        dims = shape(tok, INSTRUCTION + opening, answer)
        if dims[1] < MIN_ANSWER:
            excluded["answer_shorter_than_minimum"] += 1
            continue
        if sum(dims) + 1 > SEQ:
            excluded["record_over_context"] += 1
            continue
        counts[edition] += 1
        supply[dims][edition] += 1
    prefix_counts = Counter()
    answer_counts = Counter()
    for (prefix, answer), sources in pool.items():
        prefix_counts[prefix] += sum(sources.values())
        answer_counts[answer] += sum(sources.values())
    matches = Counter()
    support = Counter()
    tape = bytearray()
    for dims, editions in sorted(supply.items()):
        left = sum(pool.get(dims, {}).values())
        support["prefix_length_exists"] += sum(editions.values()) if prefix_counts[dims[0]] else 0
        support["answer_length_exists"] += sum(editions.values()) if answer_counts[dims[1]] else 0
        support["joint_shape_exists"] += sum(editions.values()) if left else 0
        for edition, count in sorted(editions.items()):
            n = min(left, count)
            if n:
                matches[edition] += n
                # Control can realize the identical pattern. Scope: before any
                # actual selected source/family/split, shuffle or epoch.
                tape.extend((bytes(dims[0]) + bytes([1])*dims[1] + bytes([2, 0])) * n)
                left -= n
    return {
        "story_candidate_records_by_edition": dict(counts),
        "excluded": dict(excluded),
        "story_matching_upper_bound_by_edition": dict(matches),
        "story_matching_upper_bound": sum(matches.values()),
        "story_records_with_marginal_or_joint_control_support": dict(support),
        "packed_geometry_at_cardinality_upper_bound": packed_counts(tape, SEQ),
        "batch_size": BATCH,
    }


def read_stories(root, path, inventory_sha):
    inventory = json.loads(pinned(path, inventory_sha))["editions"]
    for edition, rev in BOOKS.items():
        if inventory[edition]["commit"] != rev:
            raise ValueError("wrong edition revision")
        by_path = defaultdict(dict)
        for row in inventory[edition]["rows"]:
            by_path[row["path"]][row["id"]] = row
        for file, rows in by_path.items():
            raw = subprocess.check_output(["git", "-C", str(root / edition), "show", f"{rev}:{file}"])
            extracted = list(stories(raw))
            if len(extracted) != len(rows) or {uid for uid, _, _ in extracted} != set(rows):
                raise ValueError("edition inventory mismatch")
            for uid, body, structured in extracted:
                r = rows[uid]
                if (r["xhtml_sha256"], r["text_sha256"], r["structured"]) != (sha(raw), sha(body.encode()), structured):
                    raise ValueError("edition text or markup mismatch")
                if not structured:
                    yield edition, body


def audit(records, tokenizer, root, inventory, inventory_sha):
    raw = pinned(records, RECORDS)
    pinned(tokenizer, TOKENIZER)
    tok = load_tokenizer(tokenizer)
    pool, controls = add_control(tok, (json.loads(r) for r in raw.splitlines() if r.strip()))
    return {
        **size_openings(tok, read_stories(root, inventory, inventory_sha), pool),
        "input_sha256": {"records": RECORDS, "tokenizer": TOKENIZER, "inventory": inventory_sha},
        "control_geometry_candidates_by_source": dict(controls),
        "rule": "exact leading masked count and assistant token count, complete supervised EOS, first whole paragraph as opening",
        "scope": "eligibility upper bound from three pinned editions and retained instruction-CE train records; no selection or rights/holdout decision",
        "training_authorized": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "tokenizer", "root", "inventory"):
        p.add_argument(name, type=Path)
    p.add_argument("inventory_sha")
    a = p.parse_args()
    print(json.dumps(audit(a.records, a.tokenizer, a.root, a.inventory, a.inventory_sha), indent=2, sort_keys=True))
