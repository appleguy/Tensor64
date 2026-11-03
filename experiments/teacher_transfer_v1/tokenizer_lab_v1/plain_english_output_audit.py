#!/usr/bin/env python3
"""Off-console generated-text surface audit for Ultra's plain English target.

Does not modify student tokens, train weights, enforce semantic correctness or
add any translator, output head or runtime component to the Nintendo 64.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

MARKDOWN = re.compile(
    r"(?m)^\s{0,3}(?:#{1,6}\s|>\s|[-*+]\s|\d+[.)]\s)|"
    r"(\*\*|__|\x60{1,3}|\[[^\]\n]+\]\(https?://)"
)
HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*)?/?>")
WEB = re.compile(r"(?i)(?:https?://|www\.)[^\s]+")
LATEX = re.compile(r"\\(?:frac|sum|int|begin|end|alpha|beta|geq|leq)\b|\\[([]")
CODE = re.compile(r"(?m)^\s*(?:def |class |import |#include\s|function |//)")

def violations(text: str) -> list[str]:
    """Surface checks only: fluency/meaning need independent evaluation."""
    faults = []
    if any(ord(ch) > 127 for ch in text):
        faults.append("non_ascii")
    if any(ord(ch) < 32 and ch != "\n" for ch in text) or "\x7f" in text:
        faults.append("control_char")
    if MARKDOWN.search(text):
        faults.append("markdown")
    if HTML.search(text):
        faults.append("html")
    if WEB.search(text):
        faults.append("url")
    if LATEX.search(text):
        faults.append("latex")
    if CODE.search(text):
        faults.append("code_like")
    trimmed = text.lstrip()
    if (trimmed.startswith(("{", "[")) and
        re.search(r'"[A-Za-z_][A-Za-z_0-9]*"\s*:', trimmed)):
        faults.append("json_object")
    return faults

def audit_jsonl(source: Path, field: str, output: Path) -> dict:
    counts = Counter()
    samples = 0
    rejected = 0
    with source.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get(field), str):
                raise ValueError(f"Missing string field {field} on row {samples+1}")
            bad = violations(record[field])
            samples += 1
            rejected += bool(bad)
            counts.update(bad)
    receipt = {
        "schema": "t64-plain-english-output-surface-audit-v1",
        "evidence": "historical self-authored tokenizer diagnostic, NOT a model output quality test",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "field": field,
        "records": samples,
        "surface_rejections": rejected,
        "reason_counts": dict(sorted(counts.items())),
        "no_model_training_or_teacher_calls": True,
        "runs_off_console_only": True,
        "semantic_english_not_verified": True,
        "original_input_left_unchanged": True,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
    return receipt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--field", default="illustrative_reference")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit_jsonl(args.input, args.field, args.output)
    print("PLAIN_ENGLISH_SURFACE_AUDIT_OK", json.dumps(result, sort_keys=True))

if __name__ == "__main__":
    main()
