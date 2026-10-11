#!/usr/bin/env python3
"""Fail-closed source manifest verification and deterministic family splitting.

JSONL input is metadata ONLY. No source bytes are read or transferred.
Use:
 python3 -B training_material/corpus_manifest.py manifest.jsonl --use pretrain
 python3 -B training_material/corpus_manifest.py manifest.jsonl --write-lock manifest.lock.json
 python3 -B training_material/corpus_manifest.py manifest.jsonl --check-lock manifest.lock.json

A lock records canonical manifest bytes and source identities. Creation never
overwrites a prior lock. Changing a manifest invalidates its existing lock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

SCHEMA_VERSION = "t64-source-v1"
USES = {"pretrain", "sft", "retrieval", "evaluation"}
RIGHTS = {"approved", "review_required", "restricted", "unknown"}
PII = {"none", "redacted", "review_required", "restricted"}
TEMPORAL = {"era_original", "era_topic_modern", "timeless", "post_era", "unknown"}
VISIBILITY = {"public_metadata", "private_text", "external_reference"}
SPLITS = {"train", "validation", "test"}
SHA = re.compile(r"^[0-9a-f]{64}$")
KEY = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{1,127}$")
CUTOFF = dt.date(2002, 9, 30)
REQUIRED = {
    "schema_version", "source_id", "source_family", "source_url", "revision",
    "artifact_sha256", "captured_at", "publication_date", "license_expression",
    "license_url", "rights_status", "permitted_uses", "pii_status", "temporal_class",
    "known_by_date", "visibility", "takedown"
}


def family_split(family: str) -> str:
    """Stable across machines, runs, source revisions and record ordering."""
    digest = hashlib.sha256(("tensor64-family-split-v1\x00" + family).encode()).digest()
    n = int.from_bytes(digest[:8], "big") % 100
    return "train" if n < 80 else "validation" if n < 90 else "test"


def iso_date(value: object, field: str, *, nullable: bool = False) -> dt.date | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{field}: expected YYYY-MM-DD")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field}: invalid date {value}") from exc


def validate_record(row: object) -> dict:
    if not isinstance(row, dict):
        raise ValueError("record must be a JSON object")
    missing = REQUIRED - row.keys()
    if missing:
        raise ValueError(f"missing: {', '.join(sorted(missing))}")
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    for field in ("source_id", "source_family"):
        if not isinstance(row[field], str) or not KEY.fullmatch(row[field]):
            raise ValueError(f"{field}: invalid identifier")
    for field in ("source_url", "license_url"):
        url = row[field]
        if not isinstance(url, str) or not (urlsplit(url).scheme in ("http", "https") and urlsplit(url).netloc):
            raise ValueError(f"{field}: absolute http(s) URL required")
    if not isinstance(row["revision"], str) or not row["revision"].strip():
        raise ValueError("revision required")
    if not isinstance(row["artifact_sha256"], str) or not SHA.fullmatch(row["artifact_sha256"]):
        raise ValueError("artifact_sha256: lowercase SHA-256 hex required")
    if not isinstance(row["license_expression"], str) or not row["license_expression"].strip():
        raise ValueError("license_expression required (use UNDETERMINED if unknown)")
    if row["rights_status"] not in RIGHTS:
        raise ValueError("invalid rights_status")
    uses = row["permitted_uses"]
    if not isinstance(uses, list) or len(uses) != len(set(map(str, uses))) or any(u not in USES for u in uses):
        raise ValueError("permitted_uses must be unique supported strings")
    if row["pii_status"] not in PII or row["temporal_class"] not in TEMPORAL:
        raise ValueError("invalid pii_status or temporal_class")
    if row["visibility"] not in VISIBILITY or not isinstance(row["takedown"], bool):
        raise ValueError("invalid visibility or takedown")
    capture = iso_date(row["captured_at"], "captured_at")
    published = iso_date(row["publication_date"], "publication_date", nullable=True)
    known = iso_date(row["known_by_date"], "known_by_date", nullable=True)
    if published and capture and published > capture:
        raise ValueError("publication_date follows captured_at")
    if known and known > CUTOFF and row["temporal_class"] != "post_era":
        raise ValueError("post-cutoff known_by_date requires post_era")
    if row["temporal_class"] == "era_original" and (not published or published > CUTOFF):
        raise ValueError("era_original requires pre-cutoff publication_date")
    if row["rights_status"] != "approved" and uses:
        raise ValueError("unapproved source must have permitted_uses=[]")
    if row["rights_status"] == "approved" and row["license_expression"] == "UNDETERMINED":
        raise ValueError("approved source cannot have undetermined license")
    return row


def eligible(row: dict, intended_use: str) -> bool:
    return bool(
        row["rights_status"] == "approved"
        and intended_use in row["permitted_uses"]
        and row["pii_status"] in ("none", "redacted")
        and row["temporal_class"] not in ("post_era", "unknown")
        and (row["temporal_class"] != "era_topic_modern"
             or (row["known_by_date"] is not None and row["known_by_date"] <= CUTOFF.isoformat()))
        and not row["takedown"]
    )


def load_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    seen_ids: set[str] = set()
    by_sha: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                row = validate_record(json.loads(raw))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            sid = row["source_id"]
            if sid in seen_ids:
                raise ValueError(f"duplicate source_id: {sid}")
            seen_ids.add(sid)
            sha = row["artifact_sha256"]
            family = row["source_family"]
            if sha in by_sha and by_sha[sha] != family:
                raise ValueError(f"identical artifact {sha[:12]} spans source families")
            by_sha[sha] = family
            if "split" in row and row["split"] != family_split(family):
                raise ValueError(f"{sid}: declared split disagrees with deterministic family split")
            rows.append(row)
    if not rows:
        raise ValueError("empty manifest")
    return rows


def canonical_digest(rows: list[dict]) -> str:
    payload = "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
                      for row in sorted(rows, key=lambda row: row["source_id"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_lock(rows: list[dict]) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": canonical_digest(rows),
        "sources": len(rows),
        "identities": [
            {"source_id": r["source_id"], "source_family": r["source_family"],
             "artifact_sha256": r["artifact_sha256"]}
            for r in sorted(rows, key=lambda r: r["source_id"])
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--use", choices=sorted(USES), default="pretrain")
    lock = ap.add_mutually_exclusive_group()
    lock.add_argument("--write-lock", type=Path)
    lock.add_argument("--check-lock", type=Path)
    ap.add_argument("--require-eligible", action="store_true")
    args = ap.parse_args(argv)
    try:
        rows = load_manifest(args.manifest)
        manifest_lock = make_lock(rows)
        if args.write_lock:
            with args.write_lock.open("x", encoding="utf-8") as fh:
                json.dump(manifest_lock, fh, indent=2, sort_keys=True)
                fh.write("\n")
        if args.check_lock:
            with args.check_lock.open(encoding="utf-8") as fh:
                if json.load(fh) != manifest_lock:
                    raise ValueError("manifest lock mismatch")
        eligible_rows = [r for r in rows if eligible(r, args.use)]
        report = {
            "schema_version": SCHEMA_VERSION,
            "manifest_sha256": manifest_lock["manifest_sha256"],
            "source_count": len(rows),
            "family_count": len({r["source_family"] for r in rows}),
            "intended_use": args.use,
            "eligible_sources": len(eligible_rows),
            "quarantined_sources": len(rows) - len(eligible_rows),
            "eligible_by_split": {s: sum(family_split(r["source_family"]) == s for r in eligible_rows)
                                  for s in ("train", "validation", "test")},
            "source_split_map": {r["source_id"]: family_split(r["source_family"]) for r in rows},
            "warning": "Eligibility relies on audited rights declarations; no source rights were independently certified.",
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2 if args.require_eligible and not eligible_rows else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"manifest error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
