"""Validate a sealed candidate evaluation panel without exposing its text."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.g2b_sft_design.templates import BOS, NAMES, document, load_tokenizer
from .audit_story_split_overlap import shingles, words
from .eval_tinystories_continuation import CAP, CTX, FRESH_PANEL, TOKENIZER, pinned

COUNTS = {"continuity": 4, "causality": 4, "ending": 4, "eos": 12, "retention": 12}


def audit(rows, tok, exposed=()):
    counts, lengths, usage = Counter(), defaultdict(list), {}
    seen_ids, seen_works = set(), set()
    prior = {gram for row in exposed for gram in shingles(words(row["prompt"]), 8)}
    for row in rows:
        family, rid, work, parts = (row[k] for k in ("family", "id", "work_id", "parts"))
        if family not in COUNTS or not rid or not work or rid in seen_ids or work in seen_works:
            raise ValueError("unknown family or reused ID/work")
        seen_ids.add(rid)
        seen_works.add(work)
        keys = {"prompt", "reference"} if family in {"eos", "retention"} else {"prompt"}
        if parts.keys() != keys or any(not isinstance(s, str) or not s.strip() for s in parts.values()):
            raise ValueError("invalid panel text parts")
        # Check prompt and reference individually as well as across the
        # prompt-to-reference boundary; do not flag substrings within one work.
        grams = set()
        for s in [*parts.values(), " ".join(parts[k] for k in ("prompt", "reference") if k in parts)]:
            grams.update(shingles(words(s), 8))
        if not shingles(words(parts["prompt"]), 8):
            raise ValueError("prompt too short to screen")
        if grams & prior or grams & usage.keys():
            raise ValueError("normalized 8-word reuse in or against panel")
        usage.update(dict.fromkeys(grams, rid))
        prompt, _ = document(tok, parts["prompt"])
        full, _ = document(tok, " ".join(parts[k] for k in ("prompt", "reference") if k in parts))
        if (len(prompt) < 2 or prompt[0] != BOS or min(prompt[1:]) < len(NAMES)
                or len(prompt) + CAP > CTX or len(full) > CTX
                or full[:len(prompt)] != prompt
                or family in {"eos", "retention"} and len(full) == len(prompt)):
            raise ValueError("not a valid raw document prefix/continuation")
        counts[family] += 1
        lengths[family].append((len(prompt), len(full) - len(prompt)))
    if counts != COUNTS:
        raise ValueError("panel family size mismatch")
    return {k: dict(count=counts[k], prompt_positions=[min(x for x, _ in v), max(x for x, _ in v)],
                    reference_positions=[min(y for _, y in v), max(y for _, y in v)])
            for k, v in lengths.items()}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "tokenizer", "exposed"):
        p.add_argument(name, type=Path)
    p.add_argument("panel_sha256")
    args = p.parse_args()
    pinned(args.panel, args.panel_sha256)
    pinned(args.tokenizer, TOKENIZER)
    pinned(args.exposed, FRESH_PANEL)
    print(json.dumps(dict(panel_sha256=args.panel_sha256, tokenizer_sha256=TOKENIZER,
                          exposed_panel_sha256=FRESH_PANEL, authored_by="Tensor64 Lead assistant",
                          scope="authored panel token/lexical feasibility only; not independently reviewed, "
                                "train-arm audited, or approved for model evaluation",
                          training_authorized=False,
                          families=audit(read(args.panel), load_tokenizer(args.tokenizer), read(args.exposed))),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
