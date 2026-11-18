"""Measure whether the incumbent ranks short answer labels above distractor labels in both orders."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOT, NAMES, USER, load_tokenizer, text_ids
from .replay_retention_development import (
    CHECKPOINT_SHA, EXPORT_SHA, FAMILIES, TOKENIZER_SHA, capture_native,
    file_sha, jsonl, pinned, prepare, verified_incumbent,
)


def pair_outcome(q_ab, q_ba):
    """Positive score difference prefers A in each order; AB has gold A, BA gold B."""
    if q_ab == 0 or q_ba == 0:
        return "label_tie"
    if q_ab > 0 and q_ba < 0:
        return "both_correct"
    if q_ab < 0 and q_ba > 0:
        return "both_wrong"
    return "always_A" if q_ab > 0 else "always_B"


def prompts(tok, row, distractor):
    answer = row["allowed"][0]
    if (not isinstance(distractor, str) or not distractor.strip()
            or distractor.casefold().strip() in {s.casefold().strip() for s in row["allowed"]}
            or any(c in distractor+answer for c in "\r\n")):
        raise ValueError("invalid contrast foil")
    stem = ("Which candidate satisfies the quoted request? Do not carry out the request yourself. "
            "Reply with the option letter only.\n<request>\n"
            + row["prompt"] + "\n</request>")
    out = []
    for a, b in ((answer, distractor), (distractor, answer)):
        body = text_ids(tok, f"{stem}\nA. {a}\nB. {b}")
        if not body or min(body) < len(NAMES) or len(body)+4 > 256:
            raise ValueError("invalid contrast prompt")
        out.append([BOS, USER, *body, EOT, ASSISTANT])
    if out[0] == out[1]:
        raise ValueError("options collapse to identical token prompts")
    return out


def run(panel, panel_sha, foils, foils_sha, tokenizer, export, arms, out, workers):
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four CPU workers")
    pinned(panel, panel_sha)
    pinned(foils, foils_sha)
    executable, binary = verified_incumbent(tokenizer, export, arms)
    tok = load_tokenizer(tokenizer)
    rows = [row for row, _ in prepare(jsonl(panel), tok)]
    distractors = json.loads(foils.read_text())
    if set(distractors) != {r["id"] for r in rows}:
        raise ValueError("missing or extra foil")
    labels = [[text_ids(tok, f"{space}{letter}") for letter in "AB"] for space in ("", " ")]
    if labels != [[[41], [42]], [[348], [411]]]:
        raise ValueError("pinned label ABI failed")
    items = [(row, prompts(tok, row, distractors[row["id"]])) for row in rows]
    if len({tuple(ids) for _, variants in items for ids in variants}) != 2*len(items):
        raise ValueError("duplicate tokenized contrast prompt")
    out.mkdir(mode=0o700)

    def compare(item):
        i, (row, variants) = item
        q6_diff = [[], []]
        q6_hashes, next_ids = [], []
        for j, prefix in enumerate(variants):
            folder = out / f"{i:02d}-{j}"
            folder.mkdir()
            ids, _, tape = capture_native(folder, executable, export, prefix, 1, 1)
            scores = np.fromfile(tape, dtype=">i4")
            for k, ((a,), (b,)) in enumerate(labels):
                q6_diff[k].append(int(scores[a])-int(scores[b]))
            q6_hashes.append(file_sha(tape))
            next_ids.append(ids[0])
        return dict(id=row["id"], family=row["family"], diff_A_minus_B_q6=q6_diff,
                    outcome=[pair_outcome(*pair) for pair in q6_diff], q6_sha256=q6_hashes, next_ids=next_ids)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(compare, enumerate(items)))
    tape = out / "contrasts.jsonl"
    tape.write_text("".join(json.dumps(r) + "\n" for r in results))
    payload = dict(panel_sha256=panel_sha, foils_sha256=foils_sha, checkpoint_sha256=CHECKPOINT_SHA,
                   export_sha256=EXPORT_SHA, tokenizer_sha256=TOKENIZER_SHA, executable_sha256=binary,
                   tape_sha256=file_sha(tape), pairs=len(results), prompts=2*len(results),
                   label_token_ids=labels, outcomes={name: dict(Counter(r["outcome"][i] for r in results))
                                                    for i, name in enumerate(("bare", "space_prefixed"))},
                   raw_output_any_label=sum(t in (41, 42, 348, 411) for r in results for t in r["next_ids"]),
                   supported_by_both_label_styles_by_family={
                       f: sum(r["family"] == f and r["outcome"] == ["both_correct", "both_correct"] for r in results)
                       for f in FAMILIES},
                   scope="Exposed contrastive diagnostic, not generation correctness or retention")
    (out / "receipt.json").write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "foils", "tokenizer", "export", "arms", "out"):
        p.add_argument(k, type=Path)
    for k in ("panel_sha", "foils_sha"):
        p.add_argument(k)
    p.add_argument("--workers", type=int, default=4)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, indent=2))
