#!/usr/bin/env python3
"""Standalone corpus admission policy: source rights, language, OCR/quality.

admit(row) -> (bool, reason). Works on Common Corpus parquet rows and
schema-v3/5 manifest rows. Fields absent from a row are not guessed: the check
that needs them is skipped and the field is reported as absent by the CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Exact license strings used by the row filter (enrich_manifest.py).
ALLOWED_LICENSES = frozenset({"Public Domain", "CC0"})
ALLOWED_LANGUAGE = "English"
ALLOWED_LANGUAGE_TYPE = "Written"
MIN_LANGUAGE_CONFIDENCE = 0.80  # applied to the first present language-confidence field
MIN_OCR_CONFIDENCE = 0.80       # applied to the first present OCR-confidence field
MIN_QUALITY_SCORE = 0.50        # applied to quality_score when not null

LANGUAGE_CONF_FIELDS = ("language_confidence", "language_score")
OCR_CONF_FIELDS = ("ocr_confidence", "ocr_score")
QUALITY_FIELDS = ("quality_score",)
TRACKED_FIELDS = ("license", "language", "language_type", *LANGUAGE_CONF_FIELDS,
                  *OCR_CONF_FIELDS, *QUALITY_FIELDS)

OK = "ok"


def _num(row: dict[str, Any], fields: tuple[str, ...]) -> tuple[bool, float | None]:
    """(field present, numeric value or None if null/non-numeric)."""
    for f in fields:
        if f in row and row[f] is not None:
            v = row[f]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
                return True, None
            return True, float(v)
    return False, None


def admit(row: dict[str, Any]) -> tuple[bool, str]:
    lic = row.get("license")
    if lic is None or lic == "":
        return False, "rights:missing_license"
    if lic not in ALLOWED_LICENSES:
        return False, "rights:license_not_allowed"

    if "language" in row:
        if row["language"] != ALLOWED_LANGUAGE:
            return False, "language:not_english"
        if "language_type" in row and row["language_type"] != ALLOWED_LANGUAGE_TYPE:
            return False, "language:not_written"
        present, conf = _num(row, LANGUAGE_CONF_FIELDS)
        if present and (conf is None or conf < MIN_LANGUAGE_CONFIDENCE):
            return False, "language:low_confidence"

    present, ocr = _num(row, OCR_CONF_FIELDS)
    if present and (ocr is None or ocr < MIN_OCR_CONFIDENCE):
        return False, "quality:low_ocr_confidence"
    present, q = _num(row, QUALITY_FIELDS)
    if present and (q is None or q < MIN_QUALITY_SCORE):
        return False, "quality:low_quality_score"
    return True, OK


def _tokens(row: dict[str, Any]) -> int:
    tc = row.get("tok_counts")
    if isinstance(tc, dict):
        return sum(v for v in tc.values() if isinstance(v, int))
    v = row.get("token_count")
    return v if isinstance(v, int) else 0


def summarize(paths, rows_limit: int | None = None) -> dict[str, Any]:
    reasons: Counter = Counter()
    tokens: Counter = Counter()
    seen: Counter = Counter()  # rows where tracked field was present and non-null
    rows = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                for f in TRACKED_FIELDS:
                    if row.get(f) is not None:
                        seen[f] += 1
                ok, reason = admit(row)
                reasons[reason] += 1
                tokens[reason] += _tokens(row)
    admitted = reasons.get(OK, 0)
    return {
        "rows": rows,
        "admit": admitted,
        "refuse": rows - admitted,
        "rows_by_reason": dict(sorted(reasons.items())),
        "tokens_by_reason": dict(sorted(tokens.items())),
        "fields_absent_in_all_rows": [f for f in TRACKED_FIELDS if seen[f] == 0],
        "field_nonnull_counts": {f: seen[f] for f in TRACKED_FIELDS},
        "thresholds": {"MIN_LANGUAGE_CONFIDENCE": MIN_LANGUAGE_CONFIDENCE,
                       "MIN_OCR_CONFIDENCE": MIN_OCR_CONFIDENCE,
                       "MIN_QUALITY_SCORE": MIN_QUALITY_SCORE,
                       "ALLOWED_LICENSES": sorted(ALLOWED_LICENSES)},
        "files": [str(p) for p in paths],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-dir", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    ap.add_argument("--glob", default="*.jsonl", help="recursive glob under --manifest-dir")
    ap.add_argument("--max-files", type=int, default=None)
    args = ap.parse_args(argv)
    paths = sorted(args.manifest_dir.rglob(args.glob))
    if args.max_files:
        paths = paths[: args.max_files]
    if not paths:
        print(f"no files match {args.glob} under {args.manifest_dir}", file=sys.stderr)
        return 2
    summary = summarize(paths)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "admit", "refuse", "rows_by_reason")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
