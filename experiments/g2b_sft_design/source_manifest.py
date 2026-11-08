"""Verify pinned, role-separated JSONL inputs for a future G2-B replay.

This format is provisional: matching a manifest hash proves integrity, not
that an external data owner has admitted its contents for training.  Callers
must separately bind an admission receipt before using non-synthetic data.
This module does not make either trainer launchable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _read_pinned(path: Path, expected: str) -> bytes:
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("expected a lower-case SHA-256")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"hash mismatch: {path.name}")
    return data


def read_manifest(path: Path, expected_sha256: str, expected_role: str, *, allow_unaccepted: bool = False, allow_empty_sft: bool = False) -> dict[str, Any]:
    """Read a manifest and its exact pinned sources, rejecting wrong-role data.

    Records use globally unique IDs, an explicit source-family ID, and either
    document text or complete chat turns.  `accepted_for_training` is required
    for chat TRAIN records, but is only a data field, not proof of admission.
    """
    if expected_role not in {"TRAIN", "DEV"}:
        raise ValueError("only TRAIN and DEV inputs are permitted")
    path = path.resolve(strict=True)
    manifest = json.loads(_read_pinned(path, expected_sha256))
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or manifest.get("role") != expected_role:
        raise ValueError("wrong manifest version or role")
    if manifest.get("phase") not in ({None, "stable", "decay", "sft"} if expected_role == "TRAIN" else {None}):
        raise ValueError("invalid manifest phase")
    sources = manifest.get("sources")
    empty_sft = (allow_empty_sft and expected_role == "TRAIN" and manifest.get("phase") == "sft"
                 and manifest.get("empty_sft") is True and sources == [])
    if not isinstance(sources, list) or (not sources and not empty_sft):
        raise ValueError("manifest requires sources")
    if manifest.get("empty_sft") is not None and not empty_sft:
        raise ValueError("invalid explicit empty SFT manifest")
    families = manifest.get("train_source_families")
    if not isinstance(families, list) or not families or any(not isinstance(x, str) or not x for x in families) or len(set(families)) != len(families):
        raise ValueError("manifest requires unique TRAIN source families")
    family_set = set(families)
    records, source_ids, record_ids, source_hashes, content_hashes = [], set(), set(), set(), set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"source_id", "path", "sha256", "kind"}:
            raise ValueError("invalid source descriptor")
        source_id, relative, kind = source["source_id"], source["path"], source["kind"]
        if not isinstance(source_id, str) or not source_id or source_id in source_ids or kind not in {"general", "chat"}:
            raise ValueError("invalid or duplicate source identity")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("source path must be relative")
        source_path = (path.parent / relative).resolve(strict=True)
        if not source_path.is_relative_to(path.parent):
            raise ValueError("source path escapes manifest directory")
        source_ids.add(source_id)
        data = _read_pinned(source_path, source["sha256"])
        source_hashes.add(source["sha256"])
        lines = data.splitlines()
        if not lines:
            raise ValueError("source is empty")
        for line in lines:
            record = json.loads(line)
            if not isinstance(record, dict) or "source_id" in record or "kind" in record:
                raise ValueError("invalid record")
            record_id, family = record.get("record_id"), record.get("source_family")
            if not isinstance(record_id, str) or not record_id or record_id in record_ids:
                raise ValueError("invalid or duplicate record identity")
            if record.get("role") != expected_role or not isinstance(family, str) or not family:
                raise ValueError("wrong record role or missing source family")
            if expected_role == "TRAIN" and family not in family_set:
                raise ValueError("record is not from a declared TRAIN family")
            if kind == "general":
                if not isinstance(record.get("text"), str) or not record["text"]:
                    raise ValueError("general record requires text")
            else:
                if expected_role == "TRAIN" and record.get("accepted_for_training") is not True and not allow_unaccepted:
                    raise ValueError("chat record is not accepted for training")
                turns = record.get("turns")
                if not isinstance(turns, list) or not turns or any(not isinstance(t, list) or len(t) != 2 or not all(isinstance(v, str) for v in t) for t in turns):
                    raise ValueError("chat record requires role/text turns")
            record_ids.add(record_id)
            content = record["text"] if kind == "general" else record["turns"]
            content_hashes.add(hashlib.sha256(json.dumps([kind, content], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest())
            records.append({"source_id": source_id, "kind": kind, **record})
    return {"role": expected_role, "phase": manifest.get("phase"), "manifest_sha256": expected_sha256, "records": records,
            "synthetic": manifest.get("synthetic") is True, "source_ids": source_ids,
            "source_hashes": source_hashes, "record_ids": record_ids, "content_hashes": content_hashes}


def verify_train_dev_disjoint(train: dict[str, Any], dev: dict[str, Any]) -> None:
    """Reject exact file, record-ID or content reuse; near-duplicate review is separate."""
    if train.get("role") != "TRAIN" or dev.get("role") != "DEV":
        raise ValueError("expected TRAIN then DEV")
    if (train["source_ids"] & dev["source_ids"] or train["source_hashes"] & dev["source_hashes"] or train["record_ids"] & dev["record_ids"]
            or train["content_hashes"] & dev["content_hashes"]):
        raise ValueError("TRAIN and DEV overlap")
