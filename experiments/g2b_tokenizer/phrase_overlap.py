#!/usr/bin/env python3
"""Deterministic CPU phrase and source-overlap audit for tokenizer panels (T-72 / SCO-827).

Audits candidate evaluation panels (such as deployment-register or curriculum panels)
against a fit-source training corpus or manifest.

Metrics computed:
- Per-unit source/family extraction
- Exact text overlap against fit-corpus documents
- Source-group classification (OVERLAP, DISJOINT, or fail-closed UNKNOWN)
- Word 3-gram occurrences and coverage against fit corpus
- UTF-8 byte counts
- Deterministic coverage-bin summaries (default edges 0.12, 0.266, 0.389)
- Independent breakdown for user and assistant roles, plus pooled
- Contamination detection (exact duplicates, source overlap, phrase coverage)

Word normalization follows study.py and panel_reconcile_v1.py:
  WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
Words are lowercased ASCII alphabetic sequences with optional embedded apostrophe.
Word 3-grams never span across unit/text boundaries.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Pinned default fit sources from study.py / panel_reconcile_v1.py
DEFAULT_TRAIN_SOURCES = ("smol-magpie-ultra-short", "smol-contraints")
DEFAULT_DEV_SOURCES = ("openhermes-50k", "everyday-conversations", "explore-instruct-rewrite")
DEFAULT_COVERAGE_BINS = (0.12, 0.266, 0.389)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def normalize_words(text: str) -> list[str]:
    """Extract lowercased word tokens from text using study.py's pinned regex.

    Embedded single apostrophes are preserved (e.g. don't, o'clock); other punctuation
    is treated as a boundary.
    """
    if not text:
        return []
    return [w.lower() for w in WORD.findall(text)]


def extract_3grams(words: list[str]) -> list[tuple[str, str, str]]:
    """Extract consecutive word 3-grams within a single text segment.

    Never spans across text boundaries.
    """
    if len(words) < 3:
        return []
    return [tuple(words[i:i + 3]) for i in range(len(words) - 2)]


class FitIndex:
    """Indexed fit corpus with exact text hashes, word 3-grams, and source manifests."""

    def __init__(
        self,
        train_sources: set[str] | None = None,
        dev_sources: set[str] | None = None,
    ):
        self.train_sources = set(train_sources if train_sources is not None else DEFAULT_TRAIN_SOURCES)
        self.dev_sources = set(dev_sources if dev_sources is not None else DEFAULT_DEV_SOURCES)
        self.exact_text_hashes: set[str] = set()
        self.word_3grams: set[tuple[str, str, str]] = set()
        self.total_texts: int = 0
        self.total_bytes: int = 0

    def add_text(self, text: str) -> None:
        if not text:
            return
        b = text.encode("utf-8")
        self.exact_text_hashes.add(hashlib.sha256(b).hexdigest())
        self.total_texts += 1
        self.total_bytes += len(b)
        words = normalize_words(text)
        for g in extract_3grams(words):
            self.word_3grams.add(g)

    def classify_source_group(self, source: str | None) -> str:
        """Classify candidate source into OVERLAP, DISJOINT, or fail-closed UNKNOWN.

        Unknown or missing source remains UNKNOWN; never counted as disjoint.
        """
        if not source:
            return "UNKNOWN"
        s = str(source).strip()
        if not s or s.upper() == "UNKNOWN":
            return "UNKNOWN"
        if s in self.train_sources:
            return "OVERLAP"
        if s in self.dev_sources:
            return "DISJOINT"
        return "UNKNOWN"

    @classmethod
    def from_corpus_jsonl(
        cls,
        path: Path,
        train_sources: set[str] | None = None,
        dev_sources: set[str] | None = None,
        require_train_role: bool = False,
    ) -> FitIndex:
        index = cls(train_sources=train_sources, dev_sources=dev_sources)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                # Form 1: Dialogue with messages
                if "messages" in d and isinstance(d["messages"], list):
                    source = d.get("source")
                    is_train = source in index.train_sources if source else False
                    if require_train_role:
                        is_train = d.get("role") == "TRAIN" or is_train
                    if is_train or not index.train_sources:
                        for m in d["messages"]:
                            # Follow study.py: train texts are assistant messages
                            if m.get("role") == "assistant":
                                content = m.get("content")
                                if isinstance(content, str):
                                    index.add_text(content)
                # Form 2: Flat row with role and text
                elif "text" in d and isinstance(d["text"], str):
                    role = d.get("role", "")
                    source = d.get("source", "")
                    if role in ("TRAIN", "assistant") or source in index.train_sources:
                        index.add_text(d["text"])
        return index

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> FitIndex:
        with manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        train_sources = set(data.get("train_sources", DEFAULT_TRAIN_SOURCES))
        dev_sources = set(data.get("dev_sources", DEFAULT_DEV_SOURCES))
        index = cls(train_sources=train_sources, dev_sources=dev_sources)
        # If the manifest embeds known text hashes or texts
        for h in data.get("exact_text_hashes", []):
            index.exact_text_hashes.add(h)
        for g in data.get("word_3grams", []):
            index.word_3grams.add(tuple(g))
        for t in data.get("texts", []):
            index.add_text(t)
        return index


class CandidateUnit:
    """Single evaluated unit with role, text, and metadata."""

    def __init__(
        self,
        unit_id: str,
        row_id: str,
        role: str,
        text: str,
        source: str | None = None,
        family: str | None = None,
    ):
        self.unit_id = str(unit_id)
        self.row_id = str(row_id)
        self.role = str(role)
        self.text = text
        self.source = source
        self.family = family
        self.utf8_bytes = len(text.encode("utf-8"))
        self.words = normalize_words(text)
        self.word_3grams = extract_3grams(self.words)

    def evaluate(self, fit: FitIndex) -> dict[str, Any]:
        n_grams = len(self.word_3grams)
        hits = sum(1 for g in self.word_3grams if g in fit.word_3grams)
        cov = (hits / n_grams) if n_grams > 0 else None

        exact_overlap = bool(self.text and (sha256_text(self.text) in fit.exact_text_hashes))
        source_group = fit.classify_source_group(self.source)

        return {
            "unit_id": self.unit_id,
            "row_id": self.row_id,
            "role": self.role,
            "source": self.source,
            "family": self.family,
            "utf8_bytes": self.utf8_bytes,
            "word_count": len(self.words),
            "word_3gram_occurrences": n_grams,
            "word_3gram_occurrences_in_fit": hits,
            "word_3gram_coverage": round(cov, 6) if cov is not None else None,
            "exact_text_overlap": exact_overlap,
            "source_group_overlap": source_group,
        }


def parse_candidate_rows(
    rows: list[dict[str, Any]],
    admitted_ids: set[str] | None = None,
) -> list[CandidateUnit]:
    """Parse various candidate JSONL formats into normalized CandidateUnits."""
    units: list[CandidateUnit] = []

    for idx, row in enumerate(rows):
        row_id = str(row.get("id", f"row-{idx:04d}"))
        if admitted_ids is not None and row_id not in admitted_ids:
            continue

        source = row.get("source")
        family = row.get("family")

        # Format A: Curriculum panel format (prompt + illustrative_reference)
        if "prompt" in row and "illustrative_reference" in row:
            p_text = row["prompt"]
            if isinstance(p_text, str):
                units.append(CandidateUnit(
                    unit_id=f"{row_id}:prompt",
                    row_id=row_id,
                    role="user",
                    text=p_text,
                    source=source,
                    family=family,
                ))
            r_text = row["illustrative_reference"]
            if isinstance(r_text, str):
                units.append(CandidateUnit(
                    unit_id=f"{row_id}:reference",
                    row_id=row_id,
                    role="assistant",
                    text=r_text,
                    source=source,
                    family=family,
                ))

        # Format B: Dialogue with messages list
        elif "messages" in row and isinstance(row["messages"], list):
            for m_idx, m in enumerate(row["messages"]):
                role = m.get("role", "unknown")
                content = m.get("content", "")
                if isinstance(content, str):
                    units.append(CandidateUnit(
                        unit_id=f"{row_id}:m{m_idx}:{role}",
                        row_id=row_id,
                        role=role,
                        text=content,
                        source=source,
                        family=family,
                    ))

        # Format C: Flat record with text and role
        elif "text" in row and isinstance(row["text"], str):
            role = row.get("role", "assistant")
            units.append(CandidateUnit(
                unit_id=row_id,
                row_id=row_id,
                role=role,
                text=row["text"],
                source=source,
                family=family,
            ))

    return units


def summarize_units(
    unit_evals: list[dict[str, Any]],
    bin_edges: tuple[float, ...] = DEFAULT_COVERAGE_BINS,
) -> dict[str, Any]:
    """Compute deterministic coverage-bin and role summaries."""
    total_units = len(unit_evals)
    total_bytes = sum(u["utf8_bytes"] for u in unit_evals)
    total_words = sum(u["word_count"] for u in unit_evals)
    total_grams = sum(u["word_3gram_occurrences"] for u in unit_evals)
    total_hits = sum(u["word_3gram_occurrences_in_fit"] for u in unit_evals)
    overall_cov = (total_hits / total_grams) if total_grams > 0 else None

    exact_overlap_count = sum(1 for u in unit_evals if u["exact_text_overlap"])
    source_counts = collections.Counter(u["source_group_overlap"] for u in unit_evals)

    # Coverage bins (e.g. < 0.12, 0.12-0.266, 0.266-0.389, >= 0.389)
    # Units with fewer than 3 words (cov is None) are tracked separately.
    units_without_3grams = [u for u in unit_evals if u["word_3gram_coverage"] is None]
    valid_units = [u for u in unit_evals if u["word_3gram_coverage"] is not None]

    bounds = [-math.inf] + list(bin_edges) + [math.inf]
    bins_out = []

    for bi, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        b_units = [u for u in valid_units if lo <= u["word_3gram_coverage"] < hi]
        b_bytes = sum(u["utf8_bytes"] for u in b_units)
        b_exact = sum(1 for u in b_units if u["exact_text_overlap"])
        b_sources = collections.Counter(u["source_group_overlap"] for u in b_units)
        b_mean_cov = (sum(u["word_3gram_coverage"] for u in b_units) / len(b_units)) if b_units else None

        bins_out.append({
            "bin_index": bi,
            "coverage_lo": None if lo == -math.inf else round(lo, 6),
            "coverage_hi": None if hi == math.inf else round(hi, 6),
            "units": len(b_units),
            "bytes": b_bytes,
            "byte_share": round(b_bytes / total_bytes, 6) if total_bytes > 0 else 0.0,
            "mean_coverage": round(b_mean_cov, 6) if b_mean_cov is not None else None,
            "exact_text_overlap_count": b_exact,
            "source_group_counts": {
                "OVERLAP": b_sources.get("OVERLAP", 0),
                "DISJOINT": b_sources.get("DISJOINT", 0),
                "UNKNOWN": b_sources.get("UNKNOWN", 0),
            },
        })

    return {
        "units": total_units,
        "bytes": total_bytes,
        "word_count": total_words,
        "word_3gram_occurrences": total_grams,
        "word_3gram_occurrences_in_fit": total_hits,
        "word_3gram_coverage": round(overall_cov, 6) if overall_cov is not None else None,
        "exact_text_overlap_count": exact_overlap_count,
        "exact_text_overlap_share": round(exact_overlap_count / total_units, 6) if total_units > 0 else 0.0,
        "source_group_counts": {
            "OVERLAP": source_counts.get("OVERLAP", 0),
            "DISJOINT": source_counts.get("DISJOINT", 0),
            "UNKNOWN": source_counts.get("UNKNOWN", 0),
        },
        "coverage_bins": bins_out,
        "units_without_3grams": {
            "units": len(units_without_3grams),
            "bytes": sum(u["utf8_bytes"] for u in units_without_3grams),
        },
    }


def audit_candidate(
    candidate_rows: list[dict[str, Any]],
    fit: FitIndex,
    bin_edges: tuple[float, ...] = DEFAULT_COVERAGE_BINS,
    admitted_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Execute the full deterministic CPU phrase and source-overlap audit."""
    units = parse_candidate_rows(candidate_rows, admitted_ids=admitted_ids)
    evals = [u.evaluate(fit) for u in units]

    assistant_evals = [u for u in evals if u["role"] == "assistant"]
    user_evals = [u for u in evals if u["role"] == "user"]

    pooled_summary = summarize_units(evals, bin_edges)
    assistant_summary = summarize_units(assistant_evals, bin_edges)
    user_summary = summarize_units(user_evals, bin_edges)

    # Contamination diagnostics
    exact_count = pooled_summary["exact_text_overlap_count"]
    overlap_source_count = pooled_summary["source_group_counts"]["OVERLAP"]
    high_cov = (pooled_summary["word_3gram_coverage"] or 0.0) >= 0.25

    reasons: list[str] = []
    if exact_count > 0:
        reasons.append(f"exact_duplicate_detected: {exact_count} units match fit-corpus text")
    if overlap_source_count > 0:
        reasons.append(f"train_source_overlap_detected: {overlap_source_count} units share training source group")
    if high_cov:
        reasons.append(f"high_phrase_overlap: overall 3-gram coverage is {pooled_summary['word_3gram_coverage']}")

    is_contaminated = bool(exact_count > 0 or overlap_source_count > 0 or high_cov)

    return {
        "metadata": {
            "tool": "phrase_overlap.py",
            "version": "v1.0",
            "evidence": "HOST CPU measurement, deterministic",
            "bin_edges": list(bin_edges),
            "word_regex": WORD.pattern,
        },
        "contamination": {
            "contaminated": is_contaminated,
            "reasons": reasons if reasons else ["no_contamination_detected"],
        },
        "summary": {
            "pooled": pooled_summary,
            "assistant": assistant_summary,
            "user": user_summary,
        },
        "units": evals,
    }


def filter_by_abi(rows: list[dict[str, Any]], abi_path: Path) -> set[str]:
    """Filter rows according to candidate ABI (ASCII allowed bytes and control spellings)."""
    with abi_path.open("r", encoding="utf-8") as f:
        abi = json.load(f)
    allowed = set(abi["allowed_bytes"])
    controls = tuple("<|t64_" + name + "|>" for name in sorted(abi["native_control_ids"]))

    admitted_ids: set[str] = set()
    for row in rows:
        row_id = str(row.get("id", ""))
        texts: list[str] = []
        if "prompt" in row and "illustrative_reference" in row:
            texts.extend([row["prompt"], row["illustrative_reference"]])
        elif "messages" in row and isinstance(row["messages"], list):
            texts.extend([m.get("content", "") for m in row["messages"]])
        elif "text" in row:
            texts.append(row["text"])

        clean = True
        for t in texts:
            if any(ord(ch) not in allowed for ch in t):
                clean = False
                break
            if any(ctrl in t for ctrl in controls):
                clean = False
                break
        if clean:
            admitted_ids.add(row_id)
    return admitted_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic CPU phrase and source-overlap audit")
    parser.add_argument("--candidate-jsonl", type=Path, required=True, help="Candidate panel JSONL")
    parser.add_argument("--fit-source", type=Path, help="Fit-source corpus JSONL")
    parser.add_argument("--fit-manifest", type=Path, help="Fit manifest JSON")
    parser.add_argument("--abi", type=Path, help="Optional candidate_abi_v1.json to filter admitted rows")
    parser.add_argument("--coverage-bins", type=float, nargs="+", default=list(DEFAULT_COVERAGE_BINS),
                        help="Coverage bin edges (default: 0.12 0.266 0.389)")
    parser.add_argument("--output", type=Path, help="Output JSON path (default: stdout)")
    parser.add_argument("--receipt", type=Path, help="Optional private receipt JSON output path")

    args = parser.parse_args(argv)

    if not args.fit_source and not args.fit_manifest:
        # Default fallback to plain_ascii_core_CANDIDATE_ONLY.jsonl if present
        default_fit = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2/source-inputs/plain_ascii_core_CANDIDATE_ONLY.jsonl")
        if default_fit.exists():
            args.fit_source = default_fit
        else:
            parser.error("Either --fit-source or --fit-manifest is required")

    # Load candidate rows
    with args.candidate_jsonl.open("r", encoding="utf-8") as f:
        candidate_rows = [json.loads(line) for line in f if line.strip()]

    # ABI filter if provided
    admitted_ids = None
    if args.abi:
        admitted_ids = filter_by_abi(candidate_rows, args.abi)

    # Load fit index
    if args.fit_manifest:
        fit = FitIndex.from_manifest(args.fit_manifest)
    else:
        fit = FitIndex.from_corpus_jsonl(args.fit_source)

    bin_edges = tuple(sorted(args.coverage_bins))
    report = audit_candidate(candidate_rows, fit, bin_edges=bin_edges, admitted_ids=admitted_ids)

    # Add file hashes to report
    report["input_hashes"] = {
        "candidate_jsonl": {
            "path": str(args.candidate_jsonl),
            "sha256": sha256_file(args.candidate_jsonl),
        },
        "fit_source": {
            "path": str(args.fit_source) if args.fit_source else None,
            "sha256": sha256_file(args.fit_source) if args.fit_source else None,
        },
    }

    dumped_json = json.dumps(report, indent=2, sort_keys=True) + "\n"

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(dumped_json, encoding="utf-8")
        out_sha = sha256_text(dumped_json)
        print(f"Audit written to {args.output} (sha256: {out_sha})")
    else:
        sys.stdout.write(dumped_json)

    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt_data = {
            "tool": "phrase_overlap.py",
            "candidate_sha256": report["input_hashes"]["candidate_jsonl"]["sha256"],
            "fit_source_sha256": report["input_hashes"]["fit_source"]["sha256"],
            "report_sha256": sha256_text(dumped_json),
            "contaminated": report["contamination"]["contaminated"],
            "reasons": report["contamination"]["reasons"],
            "pooled_units": report["summary"]["pooled"]["units"],
            "pooled_bytes": report["summary"]["pooled"]["bytes"],
            "word_3gram_coverage": report["summary"]["pooled"]["word_3gram_coverage"],
        }
        args.receipt.write_text(json.dumps(receipt_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Receipt written to {args.receipt}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
