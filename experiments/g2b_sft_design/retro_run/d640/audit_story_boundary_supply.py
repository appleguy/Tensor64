"""Measure how many intact stories can be exactly geometry-matched at paragraph boundaries."""
import argparse
from collections import Counter, defaultdict, deque
from itertools import chain
import json
from pathlib import Path
import subprocess

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import (
    INSTRUCTION, MIN_ANSWER, MIN_OPENING, RECORDS, SEQ, TOKENIZER,
    add_control, load_tokenizer, packed_counts, pinned, read_stories, sha, shape,
    size_openings, text_ids,
)
from experiments.g2b_sft_design.retro_run.d640.audit_story_split_overlap import words
from experiments.g2b_sft_design.retro_run.d640.inventory_story_supplement import EDITIONS, pg_stories, potter_stories

MAX_OPENING = 256
EDITION_SHA = "e1e65410bb31e7e1f51eb1de915a0b3ca46a5ae0cd296971c61e745c4e50dae6"
SUPPLEMENT_SHA = "48e0b66f926f789ebeb4a00e625650728100a10653e19d979a43e6480f4b97b7"


def read_supplement(root, path):
    editions = json.loads(pinned(path, SUPPLEMENT_SHA))["editions"]
    for key, (url, rev, _) in sorted(EDITIONS.items()):
        edition = editions[key]
        if (edition["repo"], edition["commit"]) != (url, rev):
            raise ValueError("supplement repository or revision mismatch")
        by_path = defaultdict(dict)
        for row in edition["rows"]:
            by_path[row["path"]][row["id"]] = row
        for file, expected in sorted(by_path.items()):
            raw = subprocess.check_output(["git", "-C", str(root / key), "show", f"{rev}:{file}"])
            rows = list(potter_stories(raw) if key == "potter" else pg_stories(raw, key))
            if len(rows) != len(expected) or {uid for uid, _ in rows} != set(expected):
                raise ValueError("supplement locator mismatch")
            input_sha = sha(raw)
            for uid, body in rows:
                row = expected[uid]
                if (input_sha != row["input_sha256"] or row["structured"] != (body is None)
                        or (body is not None and sha(body.encode()) != row["text_sha256"])):
                    raise ValueError("supplement source or text SHA mismatch")
                if body is not None:
                    yield f"supplement:{key}", body


def allocate(options, capacity):
    """Maximum cardinality with at most one shape per work and finite controls per shape."""
    occupants = defaultdict(set)
    assigned = {}
    for start in range(len(options)):
        to_visit = deque([start])
        seen = {start}
        came_from = {}
        endpoint = None
        while to_visit and endpoint is None:
            i = to_visit.popleft()
            for dims in sorted(options[i]):
                if dims in came_from or not capacity.get(dims):
                    continue
                came_from[dims] = i
                if len(occupants[dims]) < capacity[dims]:
                    endpoint = dims
                    break
                for other in sorted(occupants[dims] - seen):
                    seen.add(other)
                    to_visit.append(other)
        while endpoint is not None:
            i = came_from[endpoint]
            old = assigned.get(i)
            if old is not None:
                occupants[old].remove(i)
            occupants[endpoint].add(i)
            assigned[i] = endpoint
            endpoint = old
    return assigned


def size_boundaries(tok, rows, pool):
    capacity = {dims: sum(sources.values()) for dims, sources in pool.items()}
    shape_sets, names = [], []
    seen, counts, supported = set(), Counter(), Counter()
    for edition, body in rows:
        norm = words(body)
        if norm in seen:
            continue
        seen.add(norm)
        paras = body.split("\n\n")
        choices = set()
        eligible = False
        for cut in range(1, len(paras)):
            opening, answer = "\n\n".join(paras[:cut]), "\n\n".join(paras[cut:])
            if not MIN_OPENING <= len(text_ids(tok, opening)) <= MAX_OPENING:
                continue
            dims = shape(tok, INSTRUCTION + opening, answer)
            if dims[1] >= MIN_ANSWER and sum(dims) + 1 <= SEQ:
                eligible = True
                if capacity.get(dims):
                    choices.add(dims)
        if eligible:
            counts[edition] += 1
            if choices:
                supported[edition] += 1
                shape_sets.append(choices)
                names.append(edition)
    matched = allocate(shape_sets, capacity)
    realized = Counter(names[i] for i in matched)
    shape_hist = Counter(matched.values())
    tape = b"".join((bytes(p) + bytes([1])*a + bytes([2, 0])) * n
                    for (p, a), n in sorted(shape_hist.items()))
    return {
        "eligible_works_by_edition": dict(counts),
        "works_with_supported_shape_by_edition": dict(supported),
        "exact_cardinality_upper_bound": len(matched),
        "one_maximum_assignment_by_edition": dict(realized),
        "one_maximum_assignment_geometry": packed_counts(tape, SEQ),
        "packed_geometry_scope": "unshuffled hypothetical concatenation before actual source selection or batch drops",
    }


def audit(records, tokenizer, primary, supplement):
    raw = pinned(records, RECORDS)
    pinned(tokenizer, TOKENIZER)
    tok = load_tokenizer(tokenizer)
    pool, _ = add_control(tok, (json.loads(row) for row in raw.splitlines() if row.strip()))
    rows = list(chain(read_stories(primary, primary / "inventory.json", EDITION_SHA),
                      read_supplement(supplement, supplement / "supplement.json")))
    return {
        "first_paragraph_only_six_editions": size_openings(tok, rows, pool),
        "any_whole_paragraph_boundary_six_editions": size_boundaries(tok, rows, pool),
        "input_sha256": {"records": RECORDS, "tokenizer": TOKENIZER,
                         "primary_inventory": EDITION_SHA, "supplement_inventory": SUPPLEMENT_SHA},
        "opening_length_tokens_in_multi_boundary_screen": [MIN_OPENING, MAX_OPENING],
        "training_authorized": False,
        "scope": "exact geometry upper bound; not a source-review, rights, val or near-duplicate decision",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "tokenizer", "primary", "supplement"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.records, a.tokenizer, a.primary, a.supplement), indent=2, sort_keys=True))
