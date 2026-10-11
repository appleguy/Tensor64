#!/usr/bin/env python3
"""Fail-closed E1-E4 Tensor64 corpus-mixture feasibility planner.

Does not write training data, repeat scarce documents to meet target weights,
or read source content. Source-family categories MUST be supplied explicitly.
Without audited manifest+lock+ingestion summary, all scenarios remain blocked.
Byte-based feasibility is not a token-count or loss-quality estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict

try:
    from .corpus_manifest import family_split, load_manifest
    from .ingest_verified_text import validate_lock
except ImportError:
    from corpus_manifest import family_split, load_manifest
    from ingest_verified_text import validate_lock

HERE = Path(__file__).resolve().parent
CATEGORIES = ("educational", "simple_narrative", "retro_explanatory", "short_dialogue")
WEIGHTS = {
    "E1_general_first": [70, 20, 5, 5],
    "E2_balanced": [55, 20, 15, 10],
    "E3_retro_heavy": [35, 15, 35, 15],
    "E4_existing_approximation": [20, 30, 40, 10],
}


def load_eval_families() -> set[str]:
    families: set[str] = set()
    for name in ("retro_eval_60_v1.jsonl", "retro_eval_210_v2.jsonl"):
        for line in (HERE / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                families.add(json.loads(line)["source_family"])
    return families


def plan(target_bytes: int, summary: dict | None = None, mapping: dict | None = None,
         manifest: list[dict] | None = None) -> dict:
    if target_bytes <= 0:
        raise ValueError("target_bytes must be positive")
    capacities = dict.fromkeys(CATEGORIES, 0)
    by_family = (summary or {}).get("by_family", {})
    eval_families = load_eval_families()
    blockers = []
    if summary is None or mapping is None or manifest is None:
        blockers.append("No locked, eligible source manifest/ingestion summary provided")
    else:
        validated = {r["source_family"] for r in manifest if r["rights_status"] == "approved" and "pretrain" in r["permitted_uses"]}
        for family, values in sorted(by_family.items()):
            if family not in mapping or mapping[family] not in capacities:
                blockers.append("Missing or invalid category for source family " + family)
                continue
            if family not in validated:
                blockers.append("Source family not declared approved for pretraining: " + family)
                continue
            if family in eval_families:
                blockers.append("Evaluation-source family must not enter training: " + family)
                continue
            if family_split(family) != "train":
                blockers.append("Validation/test split family must not enter training: " + family)
                continue
            if values.get("split") != "train" or not isinstance(values.get("unique_utf8_bytes"), int):
                blockers.append("Invalid ingestion summary for " + family)
                continue
            capacities[mapping[family]] += values["unique_utf8_bytes"]
    reports = {}
    for name, weight_values in WEIGHTS.items():
        target = {category: target_bytes * fraction // 100
                  for category, fraction in zip(CATEGORIES, weight_values)}
        # Last category gets rounding remainder; no implicit oversampling.
        target[CATEGORIES[-1]] += target_bytes - sum(target.values())
        deficits = {category: max(0, target[category] - capacities[category]) for category in CATEGORIES}
        reports[name] = {
            "target_percent": dict(zip(CATEGORIES, weight_values)),
            "target_unique_utf8_bytes": target,
            "available_unique_utf8_bytes": capacities,
            "deficit_unique_utf8_bytes": deficits,
            "feasible_for_unique_byte_budget": not any(deficits.values()) and not blockers,
            "training_ready": False,
        }
    return {
        "schema_version": "t64-mix-dryrun-v1", "target_unique_utf8_bytes": target_bytes,
        "source_family_classification": mapping or {},
        "global_blockers": blockers,
        "evaluation_families_excluded": len(eval_families),
        "scenarios": reports,
        "training_ready": False,
        "next_gate": "Add independent license approval, token counts, duplicate/semantic checks, human factual verification and resource approval before any training.",
        "limitations": "Unique bytes from prevalidated ingestion are NOT a token-count, source legal certification or sufficient training quality measure.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-bytes", type=int, default=10_000_000)
    ap.add_argument("--ingestion-summary", type=Path)
    ap.add_argument("--family-categories", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--lock", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)
    try:
        fields = (args.ingestion_summary, args.family_categories, args.manifest, args.lock)
        if any(x is not None for x in fields) and not all(x is not None for x in fields):
            raise ValueError("ingestion-summary, family-categories, manifest and lock must all be supplied together")
        summary = mapping = manifest = None
        if all(x is not None for x in fields):
            summary = json.loads(args.ingestion_summary.read_text())
            mapping = json.loads(args.family_categories.read_text())
            manifest = load_manifest(args.manifest)
            validate_lock(manifest, args.lock)
            if summary.get("manifest_sha256") != json.loads(args.lock.read_text())["manifest_sha256"]:
                raise ValueError("ingestion summary does not match source manifest")
        result = plan(args.target_bytes, summary, mapping, manifest)
        output = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.report:
            with args.report.open("x", encoding="utf-8") as f:
                f.write(output)
        print(output)
        return 0
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
        print(f"mixture planning error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
