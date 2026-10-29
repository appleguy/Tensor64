#!/usr/bin/env python3
"""Fail-closed, aggregate-only validation of Tensor64 split membership receipts.

Each input is a JSON object containing ``schema_version``, ``role``,
``tokenizer_sha256`` and ``items``. Each item has opaque SHA-256 fields
``item_key_sha256``, ``source_sha256`` and ``normalized_sha256``. The checker
prints only role counts, receipt digests and aggregate intersections. It never
prints item keys or source hashes.

This proves only disjointness under the enumerated exact-hash rules. It does
not clear lexical/semantic contamination, historical unresolved hits, rights,
or establish that a receipt is independently accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "t64-split-membership-v1"
ROLES = ("train", "selection", "confirmation", "lockbox")
CURRENT_TOKENIZER_SHA256 = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
FIELDS = ("item_key_sha256", "source_sha256", "normalized_sha256")


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{label}: expected lowercase SHA-256 hex")
    return value


def load_receipt(path: Path, expected_role: str) -> tuple[dict, str]:
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{expected_role}: invalid JSON receipt") from exc
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
        raise ValueError(f"{expected_role}: unsupported receipt schema")
    if doc.get("role") != expected_role:
        raise ValueError(f"{expected_role}: receipt role mismatch")
    tokenizer = _sha(doc.get("tokenizer_sha256"), f"{expected_role}.tokenizer_sha256")
    if tokenizer != CURRENT_TOKENIZER_SHA256:
        raise ValueError(f"{expected_role}: tokenizer SHA is not the selected b6f63 Global-mass map")
    items = doc.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{expected_role}: missing or empty items")
    seen_keys: set[str] = set()
    normalized = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{expected_role}: item {index} is not an object")
        value = tuple(_sha(item.get(field), f"{expected_role}.items[{index}].{field}") for field in FIELDS)
        if value[0] in seen_keys:
            raise ValueError(f"{expected_role}: duplicate item key")
        seen_keys.add(value[0])
        normalized.append(value)
    return {"role": expected_role, "tokenizer_sha256": tokenizer, "items": normalized}, hashlib.sha256(raw).hexdigest()


def validate_receipts(paths: dict[str, Path]) -> dict:
    missing = [role for role in ROLES if role not in paths]
    if missing:
        raise ValueError("missing required role receipt(s): " + ", ".join(missing))
    loaded: dict[str, dict] = {}
    digests: dict[str, str] = {}
    for role in ROLES:
        loaded[role], digests[role] = load_receipt(paths[role], role)

    intersections = []
    for i, left in enumerate(ROLES):
        left_items = loaded[left]["items"]
        for right in ROLES[i + 1:]:
            right_items = loaded[right]["items"]
            counts = {}
            for field_index, field in enumerate(FIELDS):
                a = {row[field_index] for row in left_items}
                b = {row[field_index] for row in right_items}
                counts[field] = len(a & b)
            intersections.append({"left": left, "right": right, "overlap_counts": counts})
    leaked = any(any(v for v in row["overlap_counts"].values()) for row in intersections)
    return {
        "schema_version": "t64-split-integrity-report-v1",
        "result": "FAIL_OVERLAP" if leaked else "PASS_ENUMERATED_HASH_RULES_ONLY",
        "selected_tokenizer_sha256": CURRENT_TOKENIZER_SHA256,
        "role_counts": {role: len(loaded[role]["items"]) for role in ROLES},
        "receipt_sha256": digests,
        "pairwise_intersections": intersections,
        "clearance": False,
        "limitations": [
            "Exact opaque-ID, source-byte-hash and normalized-text-hash comparisons only.",
            "Does not establish semantic or near-duplicate disjointness, rights, independent acceptance, or resource admission.",
            "Known legacy 178 train and 4 validation locked-evaluation hits remain unresolved and are not dispositioned by this report.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument(f"--{role}", type=Path, required=True, help=f"{role} membership receipt JSON")
    args = parser.parse_args(argv)
    try:
        report = validate_receipts({role: getattr(args, role) for role in ROLES})
    except (OSError, ValueError) as exc:
        print(json.dumps({"result": "FAIL_INPUT", "error": str(exc), "clearance": False}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 1 if report["result"] == "FAIL_OVERLAP" else 0


if __name__ == "__main__":
    raise SystemExit(main())
