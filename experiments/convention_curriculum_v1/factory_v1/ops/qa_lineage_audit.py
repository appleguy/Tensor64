#!/usr/bin/env python3
"""Read-only integrity audit for the shard1-w4 critic-hold lineage.

The CLI requires the private qa-pilot root explicitly. It scans the archived
before-retry hold snapshots, joins their candidate IDs to the current sealed
bundle, and verifies exact old ID/digest bindings in the recorded critic
prompt and response. Output contains counts and relative artifact paths only;
it never emits candidate text, IDs, or digests.

The hold contains recorded ID/digest pairs rather than a content seal. This
checks stored-record consistency, not an independently authenticated model
call, the complete original retry cohort, or human review. Expected counts
identify this snapshot and must be deliberately revised for a different one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HOLD_NAME = "qa-critic-held-v4.before-retry-20261110-215130.json"
CURRENT_NAME = "qa-critic-reviewed.json"
CALL_NAME = "qa-critic-pass-v4-sabi"
PROMPT_MARKER = "# CANDIDATES WITH HASHES"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ExpectedCounts:
    hold_files: int = 55
    held_entries: int = 220
    changed_candidates: int = 20


class InvalidArtifact(Exception):
    """An artifact is malformed or fails a required integrity check."""


class DuplicateJSONKey(ValueError):
    pass


def _unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise DuplicateJSONKey
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError


def _load_json(data: bytes) -> Any:
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_constant=_invalid_constant,
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _sealed_digest(obj: dict[str, Any], field: str) -> str:
    """Return the canonical Python-JSON seal used by factory_v1/qa-filter."""
    if field not in obj or not _valid_digest(obj[field]):
        raise InvalidArtifact
    projected = {key: value for key, value in obj.items() if key != field}
    encoded = json.dumps(
        projected,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return _sha256(encoded)


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return "."


def _safe_read(root: Path, rel: Path, failures: Counter[tuple[str, str]]) -> bytes | None:
    path = root / rel
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            failures[("symlink_artifact", rel.as_posix())] += 1
            return None
    try:
        if not path.is_file():
            failures[("missing_or_nonfile_artifact", rel.as_posix())] += 1
            return None
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            failures[("artifact_outside_root", rel.as_posix())] += 1
            return None
        return path.read_bytes()
    except (OSError, RuntimeError):
        failures[("unreadable_artifact", rel.as_posix())] += 1
        return None


def _parse_file_json(
    root: Path, rel: Path, failures: Counter[tuple[str, str]]
) -> Any | None:
    data = _safe_read(root, rel, failures)
    if data is None:
        return None
    try:
        return _load_json(data)
    except (
        UnicodeError,
        json.JSONDecodeError,
        DuplicateJSONKey,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        failures[("invalid_json", rel.as_posix())] += 1
        return None


def _check_candidate_seal(candidate: Any) -> bool:
    if not isinstance(candidate, dict):
        return False
    try:
        return candidate.get("candidate_sha256") == _sealed_digest(
            candidate, "candidate_sha256"
        )
    except (
        InvalidArtifact,
        TypeError,
        ValueError,
        UnicodeError,
        OverflowError,
        RecursionError,
    ):
        return False


def _extract_prompt_candidates(prompt: bytes) -> list[dict[str, Any]]:
    text = prompt.decode("utf-8")
    if text.count(PROMPT_MARKER) != 1:
        raise InvalidArtifact
    suffix = text.split(PROMPT_MARKER, 1)[1].lstrip()
    decoder = json.JSONDecoder(
        object_pairs_hook=_unique_pairs,
        parse_constant=_invalid_constant,
    )
    candidates, _end = decoder.raw_decode(suffix)
    if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
        raise InvalidArtifact
    return candidates


def _candidate_map(
    candidates: Any,
    rel: Path,
    failures: Counter[tuple[str, str]],
    *,
    check_seals: bool,
) -> dict[str, str] | None:
    if not isinstance(candidates, list):
        failures[("candidate_list_invalid", rel.as_posix())] += 1
        return None
    result: dict[str, str] = {}
    bad = False
    for candidate in candidates:
        if not isinstance(candidate, dict):
            failures[("candidate_record_invalid", rel.as_posix())] += 1
            bad = True
            continue
        candidate_id = candidate.get("candidate_id")
        digest = candidate.get("candidate_sha256")
        if not isinstance(candidate_id, str) or not candidate_id or not _valid_digest(digest):
            failures[("candidate_identity_invalid", rel.as_posix())] += 1
            bad = True
            continue
        if candidate_id in result:
            failures[("duplicate_candidate_id", rel.as_posix())] += 1
            bad = True
            continue
        if check_seals and not _check_candidate_seal(candidate):
            failures[("candidate_seal_mismatch", rel.as_posix())] += 1
            bad = True
        result[candidate_id] = digest
    return None if bad else result


def _load_current_candidates(
    root: Path,
    rel: Path,
    failures: Counter[tuple[str, str]],
) -> dict[str, str] | None:
    bundle = _parse_file_json(root, rel, failures)
    if not isinstance(bundle, dict):
        failures[("current_bundle_invalid", rel.as_posix())] += 1
        return None
    try:
        if bundle.get("review_bundle_sha256") != _sealed_digest(
            bundle, "review_bundle_sha256"
        ):
            failures[("review_bundle_seal_mismatch", rel.as_posix())] += 1
            return None
    except (
        InvalidArtifact,
        TypeError,
        ValueError,
        UnicodeError,
        OverflowError,
        RecursionError,
    ):
        failures[("review_bundle_seal_mismatch", rel.as_posix())] += 1
        return None

    drafts = bundle.get("drafts")
    candidates = drafts.get("candidates") if isinstance(drafts, dict) else None
    candidate_map = _candidate_map(candidates, rel, failures, check_seals=True)
    reviews = bundle.get("reviews")
    if not isinstance(reviews, list):
        failures[("current_reviews_invalid", rel.as_posix())] += 1
        return None
    review_map: dict[str, str] = {}
    review_bad = False
    for review in reviews:
        if not isinstance(review, dict):
            failures[("current_review_record_invalid", rel.as_posix())] += 1
            review_bad = True
            continue
        candidate_id = review.get("candidate_id")
        digest = review.get("candidate_sha256")
        if not isinstance(candidate_id, str) or not candidate_id or not _valid_digest(digest):
            failures[("current_review_identity_invalid", rel.as_posix())] += 1
            review_bad = True
            continue
        if candidate_id in review_map:
            failures[("duplicate_current_review_id", rel.as_posix())] += 1
            review_bad = True
            continue
        review_map[candidate_id] = digest
    if candidate_map is None or review_bad:
        return None
    if set(candidate_map) != set(review_map) or any(
        candidate_map[candidate_id] != review_map[candidate_id]
        for candidate_id in candidate_map
    ):
        failures[("current_review_binding_mismatch", rel.as_posix())] += 1
        return None
    return candidate_map


def _load_call(
    root: Path,
    call_rel: Path,
    failures: Counter[tuple[str, str]],
) -> tuple[dict[str, str], dict[str, str]] | None:
    before = sum(failures.values())
    prompt_rel = call_rel / "prompt.txt"
    intent_rel = call_rel / "intent.json"
    receipt_rel = call_rel / "receipt.json"
    schema_rel = call_rel / "output-schema.json"
    response_rel = call_rel / "response.json"

    prompt = _safe_read(root, prompt_rel, failures)
    intent = _parse_file_json(root, intent_rel, failures)
    receipt = _parse_file_json(root, receipt_rel, failures)
    output_schema = _safe_read(root, schema_rel, failures)
    response_bytes = _safe_read(root, response_rel, failures)
    if (
        prompt is None
        or not isinstance(intent, dict)
        or not isinstance(receipt, dict)
        or output_schema is None
        or response_bytes is None
    ):
        return None

    prompt_sha = _sha256(prompt)
    schema_sha = _sha256(output_schema)
    response_sha = _sha256(response_bytes)
    if intent.get("schema") != "t64-model-call-intent-v1":
        failures[("intent_schema_invalid", intent_rel.as_posix())] += 1
    if receipt.get("schema") != "t64-model-call-receipt-v1":
        failures[("receipt_schema_invalid", receipt_rel.as_posix())] += 1
    if intent.get("role") != "critic" or receipt.get("role") != "critic":
        failures[("critic_role_invalid", call_rel.as_posix())] += 1

    shared_fields = (
        "family",
        "critic_family",
        "model",
        "route",
        "author_family",
        "role",
        "prompt_sha256",
        "output_schema_sha256",
    )
    for field in shared_fields:
        if not isinstance(intent.get(field), str) or not intent[field]:
            failures[("intent_identity_field_missing", intent_rel.as_posix())] += 1
        if not isinstance(receipt.get(field), str) or not receipt[field]:
            failures[("receipt_identity_field_missing", receipt_rel.as_posix())] += 1
        if intent.get(field) != receipt.get(field):
            failures[("intent_receipt_field_mismatch", receipt_rel.as_posix())] += 1

    if intent.get("prompt_sha256") != prompt_sha:
        failures[("intent_prompt_sha_mismatch", intent_rel.as_posix())] += 1
    if receipt.get("prompt_sha256") != prompt_sha:
        failures[("receipt_prompt_sha_mismatch", receipt_rel.as_posix())] += 1
    if intent.get("output_schema_sha256") != schema_sha:
        failures[("intent_schema_sha_mismatch", intent_rel.as_posix())] += 1
    if receipt.get("output_schema_sha256") != schema_sha:
        failures[("receipt_schema_sha_mismatch", receipt_rel.as_posix())] += 1
    if receipt.get("response_sha256") != response_sha:
        failures[("receipt_response_sha_mismatch", receipt_rel.as_posix())] += 1
    intent_response_sha = intent.get("response_sha256")
    if intent_response_sha not in (None, "") and intent_response_sha != response_sha:
        failures[("intent_response_sha_mismatch", intent_rel.as_posix())] += 1

    prompt_candidates: list[dict[str, Any]] | None = None
    try:
        prompt_candidates = _extract_prompt_candidates(prompt)
    except (
        UnicodeError,
        json.JSONDecodeError,
        DuplicateJSONKey,
        InvalidArtifact,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        failures[("prompt_candidate_block_invalid", prompt_rel.as_posix())] += 1
    prompt_map = (
        _candidate_map(prompt_candidates, prompt_rel, failures, check_seals=True)
        if prompt_candidates is not None
        else None
    )

    response = None
    try:
        response = _load_json(response_bytes)
    except (
        UnicodeError,
        json.JSONDecodeError,
        DuplicateJSONKey,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        failures[("response_json_invalid", response_rel.as_posix())] += 1
    response_reviews = response.get("reviews") if isinstance(response, dict) else None
    response_map = _review_map(response_reviews, response_rel, failures)

    if (
        prompt_map is not None
        and response_map is not None
        and prompt_map != response_map
    ):
        failures[("prompt_response_candidate_binding_mismatch", response_rel.as_posix())] += 1

    if sum(failures.values()) != before or prompt_map is None or response_map is None:
        return None
    return prompt_map, response_map


def _review_map(
    reviews: Any,
    rel: Path,
    failures: Counter[tuple[str, str]],
) -> dict[str, str] | None:
    if not isinstance(reviews, list):
        failures[("response_reviews_invalid", rel.as_posix())] += 1
        return None
    result: dict[str, str] = {}
    bad = False
    for review in reviews:
        if not isinstance(review, dict):
            failures[("response_review_record_invalid", rel.as_posix())] += 1
            bad = True
            continue
        candidate_id = review.get("candidate_id")
        digest = review.get("candidate_sha256")
        if not isinstance(candidate_id, str) or not candidate_id or not _valid_digest(digest):
            failures[("response_review_identity_invalid", rel.as_posix())] += 1
            bad = True
            continue
        if candidate_id in result:
            failures[("duplicate_response_review_id", rel.as_posix())] += 1
            bad = True
            continue
        result[candidate_id] = digest
    return None if bad else result


def audit(
    qa_pilot_root: str | Path,
    expected: ExpectedCounts = ExpectedCounts(),
) -> dict[str, Any]:
    failures: Counter[tuple[str, str]] = Counter()
    try:
        root = Path(qa_pilot_root).resolve(strict=True)
    except (OSError, RuntimeError):
        root = Path(qa_pilot_root).absolute()
        failures[("root_unavailable", ".")] += 1
        return _report(expected, failures, 0, 0, 0, 0, 0, 0)
    if not root.is_dir():
        failures[("root_not_directory", ".")] += 1
        return _report(expected, failures, 0, 0, 0, 0, 0, 0)

    units_rel = Path("shard1-w4/run/units")
    units_dir = root / units_rel
    if any((root / part).is_symlink() for part in ("shard1-w4", "shard1-w4/run", "shard1-w4/run/units")):
        failures[("symlink_scope_directory", units_rel.as_posix())] += 1
        return _report(expected, failures, 0, 0, 0, 0, 0, 0)
    if not units_dir.is_dir():
        failures[("scope_directory_missing", units_rel.as_posix())] += 1
        return _report(expected, failures, 0, 0, 0, 0, 0, 0)

    bundle_dirs: list[Path] = []
    try:
        for unit_dir in sorted(units_dir.iterdir(), key=lambda p: p.name):
            if unit_dir.is_symlink():
                failures[("symlink_bundle_directory", _relative(root, unit_dir))] += 1
                continue
            if not unit_dir.is_dir():
                continue
            for style_dir in sorted(unit_dir.iterdir(), key=lambda p: p.name):
                if style_dir.is_symlink():
                    failures[("symlink_bundle_directory", _relative(root, style_dir))] += 1
                elif style_dir.is_dir():
                    hold = style_dir / HOLD_NAME
                    if hold.exists() or hold.is_symlink():
                        bundle_dirs.append(style_dir)
    except (OSError, RuntimeError):
        failures[("scope_directory_unreadable", units_rel.as_posix())] += 1

    hold_files = 0
    held_entries = 0
    current_joined = 0
    unchanged = 0
    changed: list[tuple[Path, str, str]] = []
    for bundle_dir in bundle_dirs:
        hold_rel = _relative(root, bundle_dir / HOLD_NAME)
        hold_obj = _parse_file_json(root, Path(hold_rel), failures)
        if hold_obj is None:
            continue
        hold_files += 1
        drafts = hold_obj.get("drafts") if isinstance(hold_obj, dict) else None
        if not isinstance(drafts, list):
            failures[("held_drafts_invalid", hold_rel)] += 1
            continue
        current_rel = Path(_relative(root, bundle_dir / CURRENT_NAME))
        current_map = _load_current_candidates(root, current_rel, failures)
        held_map: dict[str, str] = {}
        for entry in drafts:
            held_entries += 1
            if not isinstance(entry, dict):
                failures[("held_entry_invalid", hold_rel)] += 1
                continue
            candidate_id = entry.get("candidate_id")
            digest = entry.get("candidate_sha256")
            if not isinstance(candidate_id, str) or not candidate_id or not _valid_digest(digest):
                failures[("held_identity_invalid", hold_rel)] += 1
                continue
            if candidate_id in held_map:
                failures[("duplicate_held_candidate_id", hold_rel)] += 1
                continue
            held_map[candidate_id] = digest
            if current_map is None:
                continue
            if candidate_id not in current_map:
                failures[("held_id_missing_current", current_rel.as_posix())] += 1
                continue
            current_joined += 1
            current_digest = current_map[candidate_id]
            if digest == current_digest:
                unchanged += 1
            else:
                changed.append((bundle_dir, candidate_id, digest))

    bindings_verified = 0
    by_bundle: dict[Path, list[tuple[str, str]]] = {}
    for bundle_dir, candidate_id, digest in changed:
        by_bundle.setdefault(bundle_dir, []).append((candidate_id, digest))
    for bundle_dir in sorted(by_bundle, key=lambda p: _relative(root, p)):
        call_rel = Path(_relative(root, bundle_dir / "calls" / CALL_NAME))
        call_data = _load_call(root, call_rel, failures)
        if call_data is None:
            continue
        prompt_map, response_map = call_data
        prompt_rel = call_rel / "prompt.txt"
        response_rel = call_rel / "response.json"
        for candidate_id, digest in by_bundle[bundle_dir]:
            if prompt_map.get(candidate_id) != digest:
                failures[("held_binding_missing_or_mismatched_prompt", prompt_rel.as_posix())] += 1
                continue
            if response_map.get(candidate_id) != digest:
                failures[("held_binding_missing_or_mismatched_response", response_rel.as_posix())] += 1
                continue
            bindings_verified += 1

    if hold_files != expected.hold_files:
        failures[("hold_file_count_mismatch", units_rel.as_posix())] += 1
    if held_entries != expected.held_entries:
        failures[("held_entry_count_mismatch", units_rel.as_posix())] += 1
    if len(changed) != expected.changed_candidates:
        failures[("changed_candidate_count_mismatch", units_rel.as_posix())] += 1

    return _report(
        expected,
        failures,
        hold_files,
        held_entries,
        current_joined,
        unchanged,
        len(changed),
        bindings_verified,
    )


def _report(
    expected: ExpectedCounts,
    failures: Counter[tuple[str, str]],
    hold_files: int,
    held_entries: int,
    current_joined: int,
    unchanged: int,
    changed_candidates: int,
    bindings_verified: int,
) -> dict[str, Any]:
    failure_rows = [
        {"code": code, "path": path, "occurrences": occurrences}
        for (code, path), occurrences in sorted(failures.items())
    ]
    return {
        "status": "pass" if not failures else "fail",
        "scope": {
            "held_snapshot": f"shard1-w4/run/units/<unit>/<style>/{HOLD_NAME}",
            "critic_call": f"shard1-w4/run/units/<unit>/<style>/calls/{CALL_NAME}",
            "current_bundle": f"shard1-w4/run/units/<unit>/<style>/{CURRENT_NAME}",
        },
        "expected": {
            "hold_files": expected.hold_files,
            "held_entries": expected.held_entries,
            "changed_candidates": expected.changed_candidates,
        },
        "counts": {
            "hold_files": hold_files,
            "held_entries": held_entries,
            "current_joined": current_joined,
            "unchanged_candidates": unchanged,
            "changed_candidates": changed_candidates,
            "critic_bindings_verified": bindings_verified,
            "critic_bindings_failed": max(0, changed_candidates - bindings_verified),
            "failure_kinds": len(failure_rows),
            "failure_occurrences": sum(row["occurrences"] for row in failure_rows),
        },
        "failures": failure_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "qa_pilot_root",
        help="explicit private qa-pilot root (for example /Volumes/NVM/Tensor64-Private/working/qa-pilot)",
    )
    args = parser.parse_args(argv)
    report = audit(args.qa_pilot_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
