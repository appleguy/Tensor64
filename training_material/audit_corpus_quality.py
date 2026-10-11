#!/usr/bin/env python3
"""Read-only quality audit for Tensor64 retro-assistant datasets.

Audit the bundled synthetic generator without writing generated examples:
  python3 -B training_material/audit_corpus_quality.py --generator --count 10000
Audit a new source-provenanced JSONL file (does not read external datasets):
  python3 -B training_material/audit_corpus_quality.py --jsonl input.jsonl --strict

Exit status 2 means quality gates failed. This tool never edits input datasets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path
import re
import runpy
import sys
from typing import Any, Iterable, Iterator, Mapping

CUTOFF = "2002-09-30"
RIGHTS_STATES = {"approved", "review_required", "restricted", "unknown"}


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def digest(value: str) -> str:
    return hashlib.sha256(normalize(value).encode("utf-8")).hexdigest()


def generator_rows(count: int) -> Iterator[dict[str, str]]:
    source = Path(__file__).with_name("synthesize_retro_persona.py")
    module = runpy.run_path(str(source), run_name="_corpus_audit")
    # The upstream generator seeds *after* randomly constructing variations;
    # enforce deterministic sampling here without modifying upstream behavior.
    prior_rng_state = random.getstate()
    random.seed(1996)
    try:
        for domain, question, answer in module["sample_retro_pairs"](count):
            yield {
                "domain": domain, "instruction": question, "output": answer,
                "source_id": "retro_seed_generator", "rights_status": "review_required",
                "split": "train",
            }
    finally:
        random.setstate(prior_rng_state)


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{index}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{index}: expected JSON object")
            yield record


def audit(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    domains: Counter[str] = Counter()
    pairs: Counter[str] = Counter()
    questions: Counter[str] = Counter()
    answers: Counter[str] = Counter()
    split_by_answer: dict[str, set[str]] = defaultdict(set)
    split_by_source: dict[str, set[str]] = defaultdict(set)
    sources: set[str] = set()
    rights: Counter[str] = Counter()
    missing_sources = missing_rights = post_cutoff = invalid_dates = count = 0
    for count, row in enumerate(rows, 1):
        question = str(row.get("instruction", row.get("question", "")))
        answer = str(row.get("output", row.get("answer", "")))
        if not question.strip() or not answer.strip():
            raise ValueError(f"row {count}: missing instruction/question or output/answer")
        qid, aid = digest(question), digest(answer)
        pairs[digest(question + "\n" + answer)] += 1
        questions[qid] += 1
        answers[aid] += 1
        domains[str(row.get("domain", "unspecified"))] += 1
        split = str(row.get("split", "unspecified"))
        split_by_answer[aid].add(split)
        source = row.get("source_id")
        if isinstance(source, str) and source.strip():
            sources.add(source.strip())
            split_by_source[source.strip()].add(split)
        else:
            missing_sources += 1
        status = row.get("rights_status", "unknown")
        if status not in RIGHTS_STATES:
            raise ValueError(f"row {count}: invalid rights_status {status!r}")
        rights[str(status)] += 1
        if "rights_status" not in row:
            missing_rights += 1
        known_by = row.get("known_by_date")
        if known_by is not None:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(known_by)):
                invalid_dates += 1
            elif str(known_by) > CUTOFF:
                post_cutoff += 1
    return {
        "rows": count,
        "unique_exact_examples": len(pairs),
        "exact_duplicate_rows": count - len(pairs),
        "exact_duplicate_rate": round((count - len(pairs)) / count, 6) if count else 0.0,
        "unique_questions": len(questions),
        "unique_answers": len(answers),
        "answer_repetition_rate": round((count - len(answers)) / count, 6) if count else 0.0,
        "most_repeated_answer_count": max(answers.values(), default=0),
        "domains": dict(sorted(domains.items())),
        "distinct_source_ids": len(sources),
        "missing_source_id_rows": missing_sources,
        "missing_rights_status_rows": missing_rights,
        "rights_status": dict(sorted(rights.items())),
        "answers_shared_between_splits": sum(len(v) > 1 for v in split_by_answer.values()),
        "source_ids_shared_between_splits": sum(len(v) > 1 for v in split_by_source.values()),
        "post_cutoff_known_by_rows": post_cutoff,
        "invalid_known_by_date_rows": invalid_dates,
        "persona_cutoff": CUTOFF,
        "limitations": [
            "Normalization detects exact text repetition, not semantic paraphrases or factual overlap.",
            "Source IDs do not verify that the underlying claims are supported.",
            "Rights states and known_by_date are declarations requiring independent verification.",
            "A shared source ID can indicate an intentional family grouping; examine before blocking.",
        ],
    }


def gate(report: Mapping[str, Any], max_duplicate_rate: float) -> list[str]:
    violations = []
    if report["rows"] == 0:
        violations.append("empty dataset")
    if report["exact_duplicate_rate"] > max_duplicate_rate:
        violations.append("exact duplicate rate exceeds configured maximum")
    if report["answers_shared_between_splits"]:
        violations.append("identical answers span dataset splits")
    if report["source_ids_shared_between_splits"]:
        violations.append("source IDs span dataset splits")
    if report["missing_source_id_rows"] or report["missing_rights_status_rows"]:
        violations.append("provenance or rights status missing")
    if report["rights_status"].get("restricted", 0) or report["rights_status"].get("unknown", 0):
        violations.append("restricted or unknown rights status present")
    if report["post_cutoff_known_by_rows"] or report["invalid_known_by_date_rows"]:
        violations.append("temporal date after cutoff or malformed")
    return violations


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generator", action="store_true", help="audit existing bundled generator")
    mode.add_argument("--jsonl", type=Path, help="audit a dataset file in read-only mode")
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--strict", action="store_true", help="exit nonzero if quality gates fail")
    p.add_argument("--max-duplicate-rate", type=float, default=0.02)
    args = p.parse_args(argv)
    if args.count < 1 or not (0 <= args.max_duplicate_rate <= 1):
        p.error("count must be >=1 and duplicate rate between 0 and 1")
    try:
        report = audit(generator_rows(args.count) if args.generator else jsonl_rows(args.jsonl))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    report["gate_violations"] = gate(report, args.max_duplicate_rate)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.strict and report["gate_violations"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
