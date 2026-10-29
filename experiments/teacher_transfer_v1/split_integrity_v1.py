#!/usr/bin/env python3
"""Fail-closed, aggregate-only validation of Tensor64 split membership receipts.

Each role receipt is JSON with schema_version, role, tokenizer_sha256, and
items. Each item has item_key_sha256 plus relative source_path/source_sha256
and normalized_path/normalized_sha256 pairs. File digests are recomputed from
bytes resolved beneath explicit role roots. Output contains only aggregate
counts, receipt digests and intersections; it never prints item values or file
paths. A zero-overlap result is not a data-integrity clearance.
"""
from __future__ import annotations

import argparse
import errno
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
FILE_FIELDS = {"source_sha256": "source_path", "normalized_sha256": "normalized_path"}
ITEM_FIELDS = set(FIELDS) | set(FILE_FIELDS.values())


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{label}: expected lowercase SHA-256 hex")
    return value


def _hash_file_beneath(root: Path, relative: object, label: str) -> tuple[str, Path]:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"{label}: expected a relative POSIX file path")
    candidate = Path(relative)
    if candidate.is_absolute() or any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError(f"{label}: path must stay beneath its explicit root")
    try:
        root_real = root.resolve(strict=True)
        path_real = root_real.joinpath(candidate).resolve(strict=True)
        path_real.relative_to(root_real)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label}: file is missing or escapes its explicit root") from exc
    if not path_real.is_file():
        raise ValueError(f"{label}: expected a regular file")
    try:
        digest = hashlib.sha256(path_real.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"{label}: could not read file beneath explicit root") from exc
    return digest, path_real


def load_receipt(path: Path, expected_role: str, root: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    try:
        doc = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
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

    seen: dict[str, set[str]] = {field: set() for field in FIELDS}
    seen_files: dict[str, set[Path]] = {field: set() for field in FILE_FIELDS}
    normalized = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{expected_role}: item {index} is not an object")
        if set(item) != ITEM_FIELDS:
            raise ValueError(f"{expected_role}: item {index} has missing or unexpected fields")
        values = []
        for field in FIELDS:
            label = f"{expected_role}.items[{index}].{field}"
            claimed = _sha(item.get(field), label)
            if field in FILE_FIELDS:
                actual, resolved = _hash_file_beneath(
                    root, item.get(FILE_FIELDS[field]),
                    f"{expected_role}.items[{index}].{FILE_FIELDS[field]}")
                if claimed != actual:
                    raise ValueError(f"{label}: digest does not match file bytes")
                if resolved in seen_files[field]:
                    raise ValueError(f"{expected_role}: duplicate or aliased {field} membership")
                seen_files[field].add(resolved)
            if claimed in seen[field]:
                raise ValueError(f"{expected_role}: duplicate {field} membership")
            seen[field].add(claimed)
            values.append(claimed)
        normalized.append(tuple(values))
    return {"role": expected_role, "tokenizer_sha256": tokenizer, "items": normalized}, hashlib.sha256(raw).hexdigest()


def validate_receipts(paths: dict[str, Path], roots: dict[str, Path]) -> dict:
    missing = [role for role in ROLES if role not in paths]
    if missing:
        raise ValueError("missing required role receipt(s): " + ", ".join(missing))
    missing_roots = [role for role in ROLES if role not in roots]
    if missing_roots:
        raise ValueError("missing explicit file root(s): " + ", ".join(missing_roots))
    loaded: dict[str, dict] = {}
    digests: dict[str, str] = {}
    for role in ROLES:
        loaded[role], digests[role] = load_receipt(paths[role], role, roots[role])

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
            "Exact opaque-ID and file-byte hash comparisons only; semantic and near-duplicate checks are not performed.",
            "Does not establish rights, independent acceptance, or resource admission.",
            "Known legacy 178 train and 4 validation locked-evaluation hits remain unresolved and are not dispositioned by this report.",
        ],
    }


def _os_error_category(exc: OSError) -> str:
    """Return a path-free cause category for CLI-facing input errors."""
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
        return "file not found"
    if isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EPERM):
        return "permission denied"
    if isinstance(exc, IsADirectoryError) or exc.errno == errno.EISDIR:
        return "expected a file, found a directory"
    if isinstance(exc, NotADirectoryError) or exc.errno == errno.ENOTDIR:
        return "invalid path component"
    if exc.errno == errno.EIO:
        return "input/output error"
    return "operating system error"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument(f"--{role}", type=Path, required=True, help=f"{role} membership receipt JSON")
        parser.add_argument(f"--{role}-root", type=Path, required=True,
                            help=f"explicit root for {role} source and normalized files")
    args = parser.parse_args(argv)
    try:
        report = validate_receipts(
            {role: getattr(args, role) for role in ROLES},
            {role: getattr(args, f"{role}_root") for role in ROLES},
        )
    except OSError as exc:
        error = f"receipt input error: {_os_error_category(exc)}"
        print(json.dumps({"result": "FAIL_INPUT", "error": error, "clearance": False}, sort_keys=True), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(json.dumps({"result": "FAIL_INPUT", "error": str(exc), "clearance": False}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 1 if report["result"] == "FAIL_OVERLAP" else 0


if __name__ == "__main__":
    raise SystemExit(main())
