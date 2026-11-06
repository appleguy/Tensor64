"""Opt-in, fail-closed source binding for the WRX Tensor64 queue consumers.

The historical T: checkout remains the exact default. Source releases require
four explicit, independently pinned environment values. No Git, GPU, queue
state, process or network operation occurs in this module.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

ENV_KEYS = (
    "T64_QUEUE_SOURCE_ROOT",
    "T64_QUEUE_SOURCE_COMMIT",
    "T64_QUEUE_SOURCE_RECEIPT_SHA256",
    "T64_QUEUE_SOURCE_FILES_SHA256",
)
RECEIPT_NAME = "SOURCE_RECEIPT.json"
MANIFEST_NAME = "QUEUE_SOURCE_FILES_SHA256.json"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _under_local_root(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if (not relative or candidate.is_absolute()
            or "\\" in relative or ".." in candidate.parts
            or candidate.parts[0] in ("", ".")):
        raise RuntimeError("Unsafe source-release manifest path")
    target = root.joinpath(*candidate.parts)
    if target.is_symlink() or not target.is_file():
        raise RuntimeError(f"Release file missing or linked: {relative}")
    return target


def _read_json_pinned(path: Path, expected: str):
    if not path.is_file() or path.is_symlink() or digest(path) != expected:
        raise RuntimeError(f"Source-release pin mismatch: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Source-release metadata must be an object")
    return value


def bind_queue_source(script: str | Path, legacy_root: Path):
    """Return (source root, binding), with None binding for unchanged legacy."""
    supplied = {name: os.environ.get(name) for name in ENV_KEYS}
    if not any(value is not None for value in supplied.values()):
        return legacy_root, None
    if any(not value for value in supplied.values()):
        raise RuntimeError("Incomplete Tensor64 source-release environment pins")
    source_root = Path(supplied[ENV_KEYS[0]])
    expected_commit = supplied[ENV_KEYS[1]]
    receipt_pin = supplied[ENV_KEYS[2]]
    file_pin = supplied[ENV_KEYS[3]]
    if (not HEX40.fullmatch(expected_commit)
            or not HEX64.fullmatch(receipt_pin)
            or not HEX64.fullmatch(file_pin)):
        raise RuntimeError("Invalid Tensor64 source-release pin format")
    if (not source_root.is_absolute() or source_root.is_symlink()
            or not source_root.is_dir()):
        raise RuntimeError("Source-release root must be a real local directory")
    if os.name == "nt" and (str(source_root).startswith("\\\\")
            or source_root.drive.upper() in ("N:",)):
        raise RuntimeError("Source-release root cannot be a remote SMB directory")
    runner = Path(script).absolute()
    helper = Path(__file__).absolute()
    for candidate in (runner, helper):
        if os.path.normcase(str(candidate.parents[2])) != os.path.normcase(str(source_root)):
            raise RuntimeError("Source-release module came from a different checkout")
    receipt = _read_json_pinned(source_root / RECEIPT_NAME, receipt_pin)
    manifest = _read_json_pinned(source_root / MANIFEST_NAME, file_pin)
    if (receipt.get("commit") != expected_commit
            or manifest.get("commit") != expected_commit
            or manifest.get("receipt_sha256") != receipt_pin
            or os.path.normcase(str(receipt.get("release_path"))) != os.path.normcase(str(source_root))):
        raise RuntimeError("Source-release metadata does not identify selected source")
    if (source_root / ".git").exists():
        raise RuntimeError("Pinned source release must not contain live Git metadata")
    listed = manifest.get("files")
    keys = receipt.get("key_source_hashes")
    if not isinstance(listed, dict) or len(listed) < 100 or not isinstance(keys, dict):
        raise RuntimeError("Source-release file manifest incomplete")
    for relative in [
        "experiments/t64_quality/queue_english_facts_wrx80_v1.py",
        "experiments/t64_quality/queue_english_facts_long_wrx80_v2.py",
        "experiments/t64_quality/queue_source_release_v1.py",
    ]:
        if relative not in listed:
            raise RuntimeError(f"Missing queue implementation in source manifest: {relative}")
    binding = {
        "root": source_root,
        "commit": expected_commit,
        "receipt_pin": receipt_pin,
        "files_pin": file_pin,
        "files": listed,
        "key_files": keys,
    }
    verify_bound_source(binding, full=False)
    return source_root, binding


def verify_bound_source(binding: dict, *, full: bool = False) -> dict:
    """Independent metadata pins + key scripts, optionally the entire file set."""
    if binding is None:
        raise RuntimeError("Source-release preflight requires explicit opt-in pins")
    root = binding["root"]
    if (digest(root / RECEIPT_NAME) != binding["receipt_pin"]
            or digest(root / MANIFEST_NAME) != binding["files_pin"]):
        raise RuntimeError("Source-release receipt or manifest changed")
    for relative, wanted in binding["key_files"].items():
        if (not HEX64.fullmatch(wanted)
                or digest(_under_local_root(root, relative.replace("\\", "/"))) != wanted):
            raise RuntimeError(f"Source-release key file checksum changed: {relative}")
    for relative in [
        "experiments/t64_quality/queue_english_facts_wrx80_v1.py",
        "experiments/t64_quality/queue_english_facts_long_wrx80_v2.py",
        "experiments/t64_quality/queue_source_release_v1.py",
    ]:
        expected = binding["files"][relative]
        if not HEX64.fullmatch(expected) or digest(_under_local_root(root, relative)) != expected:
            raise RuntimeError(f"Source-release queue implementation changed: {relative}")
    if full:
        for relative, wanted in binding["files"].items():
            if not HEX64.fullmatch(wanted) or digest(_under_local_root(root, relative)) != wanted:
                raise RuntimeError(f"Source-release file checksum changed: {relative}")
    return {
        "source_root": str(root),
        "commit": binding["commit"],
        "receipt_sha256": binding["receipt_pin"],
        "files_sha256": binding["files_pin"],
        "manifest_file_count": len(binding["files"]),
        "full_verified": full,
    }
