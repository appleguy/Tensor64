#!/usr/bin/env python3
"""Validate the immutable Tensor64 60-question retro evaluation fixture.

Rejects exact question/answer duplication and source-family overlap with an
optional training source manifest. Hash lock protects against silent changes.
This is structural quality assurance, not external factual verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
try:
    from .corpus_manifest import load_manifest
except ImportError:
    from corpus_manifest import load_manifest

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "retro_eval_60_v1.jsonl"
LOCK = ROOT / "retro_eval_60_v1.lock.json"
REQUIRED = {"id", "schema_version", "split", "source_family", "domain",
            "question", "gold_answer", "source_url", "evidence_locator",
            "review_status", "frozen"}


def check(data: Path = DATA, lock: Path = LOCK, manifest: Path | None = None) -> dict:
    blob = data.read_bytes()
    rows = [json.loads(line) for line in blob.decode().splitlines() if line.strip()]
    if len(rows) != 60:
        raise ValueError(f"expected 60 examples; got {len(rows)}")
    if any(not isinstance(r, dict) or REQUIRED - r.keys() for r in rows):
        raise ValueError("invalid example schema")
    ids = [r["id"] for r in rows]
    questions = [r["question"].strip().casefold() for r in rows]
    if len(set(ids)) != len(rows) or len(set(questions)) != len(rows):
        raise ValueError("duplicate IDs or normalized questions")
    for r in rows:
        if (r["schema_version"] != "t64-eval-v1" or r["split"] != "test"
                or r["frozen"] is not True or not r["source_url"].startswith("https://")
                or not r["source_family"] or not r["gold_answer"] or not r["evidence_locator"]):
            raise ValueError(f"invalid evaluation row {r.get('id')}")
    sha = hashlib.sha256(blob).hexdigest()
    expected = json.loads(lock.read_text())
    if (expected.get("sha256") != sha or expected.get("rows") != 60
            or expected.get("schema_version") != "t64-eval-v1"):
        raise ValueError("frozen evaluation lock mismatch")
    families = {r["source_family"] for r in rows}
    if manifest:
        training_families = {r["source_family"] for r in load_manifest(manifest)
                             if "pretrain" in r["permitted_uses"] or "sft" in r["permitted_uses"]}
        shared = families & training_families
        if shared:
            raise ValueError("training/evaluation source-family leakage: " + ", ".join(sorted(shared)))
    return {"rows": len(rows), "sha256": sha, "source_families": len(families),
            "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
            "status": "STRUCTURALLY_FROZEN; human fact review and source licensing remain separate"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--lock", type=Path, default=LOCK)
    ap.add_argument("--training-manifest", type=Path)
    args = ap.parse_args(argv)
    try:
        print(json.dumps(check(args.data, args.lock, args.training_manifest), indent=2, sort_keys=True))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"eval validation error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
