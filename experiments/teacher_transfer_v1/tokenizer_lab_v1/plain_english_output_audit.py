#!/usr/bin/env python3
"""Off-console advisory surface-style audit for Ultra's English-first target.

Markdown/code/thinking/control tokens are always legal to REPRESENT in a
student tokenizer. This only observes optional user-visible formatting styles;
it does not police vocabulary, internal control IDs or train/decode a model.
No runtime weight, mapper or component is added to Nintendo 64.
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

def style_flags(text: str) -> list[str]:
    """Advisory flags on *rendered visible text*; not tokenizer rejection rules.

    Do not pass internal control-token streams here: BOS/EOS/EOT, role and
    thinking delimiters are valid student-native structural tokens, not text
    whose existence is a style violation. Markdown is representable, too.
    """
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


def violations(text: str) -> list[str]:
    """Backwards-compatible legacy name: only advisory style flags."""
    return style_flags(text)


def audit_jsonl(source: Path, field: str, output: Path) -> dict:
    counts = Counter()
    samples = 0
    flagged = 0
    with source.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get(field), str):
                raise ValueError(f"Missing string field {field} on row {samples+1}")
            bad = style_flags(record[field])
            samples += 1
            flagged += bool(bad)
            counts.update(bad)
    receipt = {
        "schema": "t64-english-first-style-observation-v2",
        "evidence": "historical self-authored tokenizer diagnostic, NOT a model output quality test",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "field": field,
        "records": samples,
        "advisory_style_flagged_records": flagged,
        "advisory_style_flag_counts": dict(sorted(counts.items())),
        "tokenizer_representation_rejections": None,  # not assessed by style audit
        "tokenizer_coverage_was_tested": False,
        "markdown_thinking_and_control_tokens_are_permitted": True,
        "model_generation_style_was_tested": False,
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
    print("ENGLISH_FIRST_ADVISORY_STYLE_AUDIT_OK", json.dumps(result, sort_keys=True))

if __name__ == "__main__":
    main()
