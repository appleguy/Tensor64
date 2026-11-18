"""Stress-test intact story coverage when record widths are exact but masks may drift."""
import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import random

from .audit_story_bedtime_supply import read_bedtime
from .audit_story_boundary_supply import EDITION_SHA, MAX_OPENING, SUPPLEMENT_SHA, allocate, read_supplement
from .audit_story_compact_additions import read_additions
from .audit_story_instruction_supply import (
    BATCH, INSTRUCTION, MIN_ANSWER, MIN_OPENING, RECORDS, SEQ, TOKENIZER,
    add_control, load_tokenizer, pinned, read_stories, sha, shape, text_ids,
)
from .audit_story_split_overlap import words

CAPS = (0, 4, 8, 16, 512)
SEEDS = (17, 42, 1997)


def inventory(tok, rows):
    seen = set()
    for edition, body in rows:
        norm = words(body)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        options = set()
        paragraphs = body.split("\n\n")
        for cut in range(1, len(paragraphs)):
            opening = "\n\n".join(paragraphs[:cut])
            if not MIN_OPENING <= len(text_ids(tok, opening)) <= MAX_OPENING:
                continue
            dims = shape(tok, INSTRUCTION + opening, "\n\n".join(paragraphs[cut:]))
            if dims[1] >= MIN_ANSWER and sum(dims) + 1 <= SEQ:
                options.add(dims)
        if options:
            yield edition, sha(body.encode()), sorted(options)


def assign(rows, capacity, cap):
    opts = []
    for _, _, shapes in rows:
        choices = {}
        for p, a in shapes:
            width = p + a
            for q in range(max(1, p - cap), min(width - MIN_ANSWER, p + cap) + 1):
                control = (q, width - q)
                if capacity.get(control):
                    pair = (p, a)
                    if control not in choices or (abs(q-p), pair) < (
                            abs(q-choices[control][0]), choices[control]):
                        choices[control] = pair
        opts.append(choices)
    matching = allocate(opts, capacity)
    return sorted(((rows[i][1], rows[i][0], opts[i][control], control)
                   for i, control in matching.items()))


def layout(shapes):
    tape = b"".join(bytes(p) + b"\1" * a + b"\2\0" for p, a in shapes)
    windows = [(offset, segment) for offset in range(0, len(tape), SEQ)
               if any(segment := tape[offset:offset+SEQ])]
    return windows


def witness(pairs):
    story, control = (layout(row[k] for row in pairs) for k in (2, 3))
    if [(i, len(w)) for i, w in story] != [(i, len(w)) for i, w in control]:
        # Label-free windows would desynchronize all later minibatches.
        return dict(synchronized_windows=False)
    delta, differing = [], 0
    labels = [[], []]
    for (_, s), (_, c) in zip(story, control, strict=True):
        n, m = sum(v != 0 for v in s), sum(v != 0 for v in c)
        if [i for i, v in enumerate(s) if v == 2] != [i for i, v in enumerate(c) if v == 2]:
            raise ValueError("EOS position drift in width-matched assignment")
        labels[0].append(n)
        labels[1].append(m)
        delta.append(n - m)
        differing += sum((v == 0) != (u == 0) for v, u in zip(s, c, strict=True))
    per_seed = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        epochs = []
        for _ in range(2):
            indices = list(range(len(delta)))
            rng.shuffle(indices)
            # Same witness order and positions; trainer drops final partial batch.
            keep = indices[:len(indices)//BATCH*BATCH]
            epochs.append(dict(
                story_labels=sum(labels[0][i] for i in keep),
                control_labels=sum(labels[1][i] for i in keep),
                batches=len(keep)//BATCH,
                max_abs_batch_label_gap=max((abs(sum(delta[i] for i in keep[k:k+BATCH]))
                                             for k in range(0, len(keep), BATCH)), default=0)))
        per_seed[str(seed)] = epochs
    gaps = [s[1]-c[1] for _, _, s, c in pairs]
    return dict(synchronized_windows=True, windows=len(story), supervised_story=sum(labels[0]),
                supervised_control=sum(labels[1]), aligned_eos=len(pairs),
                mask_position_disagreements=differing, windows_with_label_count_drift=sum(z != 0 for z in delta),
                max_abs_per_record_supervised_gap=max(map(abs, gaps), default=0),
                before_validation_split_shuffle_only=per_seed)


def measure(rows, capacity):
    result = {}
    for key, subset in (("all", rows), ("without_bierce", [r for r in rows if r[0] != "supplement:374"])):
        runs = {}
        for cap in CAPS:
            pairs = assign(subset, capacity, cap)
            runs[str(cap)] = dict(maximum_pair_count=len(pairs),
                                  story_editions=dict(Counter(row[1] for row in pairs)),
                                  one_assignment=witness(pairs))
        # No matching, split, or batch-drop constraint can raise this ceiling
        # without repeating passages; include one natural final EOS per story.
        upper = sum(1 + max(a for _, a in shapes) for _, _, shapes in subset)
        result[key] = dict(eligible_works=len(subset), drift_caps=runs,
                           single_pass_label_ceiling_over_intact_works=upper)
    return result


def audit(records, tokenizer, primary, supplement, additions, bedtime):
    data = pinned(records, RECORDS)
    pinned(tokenizer, TOKENIZER)
    tok = load_tokenizer(tokenizer)
    pool, _ = add_control(tok, (json.loads(r) for r in data.splitlines() if r.strip()))
    capacity = {dims: sum(sources.values()) for dims, sources in pool.items()}
    old, _ = read_additions(additions)
    _, new = read_bedtime(bedtime, tok)
    rows = list(inventory(tok, chain(read_stories(primary, primary / "inventory.json", EDITION_SHA),
                                     read_supplement(supplement, supplement / "supplement.json"), old, new)))
    return dict(**measure(rows, capacity), input_sha256=dict(records=RECORDS, tokenizer=TOKENIZER,
                                                            primary=EDITION_SHA, supplement=SUPPLEMENT_SHA),
                max_drift_rule="masked-prefix and answer changes equal and opposite with complete EOS at identical position",
                scope="cardinality bound and one deterministic mask witness; no final rights, split or balanced-budget selection",
                training_authorized=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("records", "tokenizer", "primary", "supplement", "additions", "bedtime"):
        cli.add_argument(k, type=Path)
    print(json.dumps(audit(**vars(cli.parse_args())), sort_keys=True, indent=2))
