#!/usr/bin/env python3
"""Build a deterministic, hash-pinned manifest from the authorized train role.

The manifest contains paths and hashes only; it never copies or prints text.
Only normalized items named by a train-role receipt can be selected. The
lockbox, Stage A, and Stage B roles are not inputs to this program.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence


SCHEMA = "tensor64-lfm25-vocab16k-train-manifest-v1"
TRAIN_RECEIPT_SCHEMA = "t64-split-membership-v1"
TARGET_TOKENIZER_SHA256 = "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
NORMALIZED_PATH_RE = re.compile(r"items/[0-9]{6}\.normalized\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
LABEL = "UNCLEAN"
RESIDUALS = [
    "178 train-role and 4 validation-role historical HMAC hits remain unmapped.",
    "297 train-role and 2 selection-role lexical candidates remain excluded without independent disposition.",
    "No complete semantic, source-family, or all-turn SFT contamination audit is claimed.",
    "The lockbox role is excluded from construction, training, scoring, and validation.",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_item_path(root: Path, relative: str) -> Path:
    if not NORMALIZED_PATH_RE.fullmatch(relative):
        raise ValueError("train receipt contains a non-normalized or unexpected item path")
    candidate = root / relative
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"train item is missing or is a symlink: {relative}")
    resolved_root = root.resolve(strict=True)
    resolved_candidate = candidate.resolve(strict=True)
    if not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError("train item path escapes the authorized train root")
    return candidate


def build_manifest(train_root: Path, receipt_path: Path, expected_receipt_sha256: str,
                   byte_budget: int, seed: str) -> dict[str, Any]:
    """Verify and choose whole normalized train documents in seeded hash order."""
    if byte_budget <= 0:
        raise ValueError("byte budget must be positive")
    if not seed:
        raise ValueError("selection seed must not be empty")
    if not SHA256_RE.fullmatch(expected_receipt_sha256):
        raise ValueError("expected train receipt SHA-256 is malformed")
    if train_root.is_symlink() or not train_root.is_dir():
        raise ValueError("train root must be an existing, non-symlink directory")
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("train receipt must be an existing, non-symlink file")

    actual_receipt_sha = sha256_file(receipt_path)
    if actual_receipt_sha != expected_receipt_sha256:
        raise ValueError("train receipt hash differs from the pinned receipt")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("train receipt is not valid UTF-8 JSON") from exc
    if not isinstance(receipt, dict):
        raise ValueError("train receipt must be a JSON object")
    if receipt.get("schema_version") != TRAIN_RECEIPT_SCHEMA:
        raise ValueError("unsupported train membership receipt schema")
    if receipt.get("role") != "train":
        raise ValueError("only the train role is allowed")
    if not str(receipt.get("data_integrity_label", "")).startswith("UNCLEAN"):
        raise ValueError("train receipt must remain labeled UNCLEAN")
    if not SHA256_RE.fullmatch(str(receipt.get("tokenizer_sha256", ""))):
        raise ValueError("train receipt tokenizer pin is malformed")

    items = receipt.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("train receipt has no item records")
    seen_keys: set[str] = set()
    entries: list[tuple[str, dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("train receipt item must be an object")
        item_key = item.get("item_key_sha256")
        normalized_path = item.get("normalized_path")
        normalized_sha = item.get("normalized_sha256")
        if not isinstance(item_key, str) or not SHA256_RE.fullmatch(item_key):
            raise ValueError("train receipt has a malformed item key")
        if item_key in seen_keys:
            raise ValueError("train receipt contains duplicate item keys")
        seen_keys.add(item_key)
        if not isinstance(normalized_path, str) or not NORMALIZED_PATH_RE.fullmatch(normalized_path):
            raise ValueError("train receipt has an unexpected normalized path")
        if not isinstance(normalized_sha, str) or not SHA256_RE.fullmatch(normalized_sha):
            raise ValueError("train receipt has a malformed normalized content hash")
        entries.append((hashlib.sha256(f"{seed}\0{item_key}".encode("utf-8")).hexdigest(), item))

    entries.sort(key=lambda pair: pair[0])
    selected: list[dict[str, Any]] = []
    byte_count = 0
    for selection_rank, item in entries:
        relative = item["normalized_path"]
        path = _safe_item_path(train_root, relative)
        actual_sha = sha256_file(path)
        if actual_sha != item["normalized_sha256"]:
            raise ValueError(f"train item hash differs from its receipt: {relative}")
        raw = path.read_bytes()
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"train item is not valid UTF-8: {relative}") from exc
        selected.append({
            "selection_rank_sha256": selection_rank,
            "item_key_sha256": item["item_key_sha256"],
            "normalized_path": relative,
            "normalized_sha256": actual_sha,
            "utf8_bytes": len(raw),
        })
        byte_count += len(raw)
        if byte_count >= byte_budget:
            break
    if byte_count < byte_budget:
        raise ValueError("train role ended before the requested UTF-8 byte budget")

    return {
        "schema": SCHEMA,
        "label": LABEL,
        "data_role": "train",
        "train_root": str(train_root.resolve(strict=True)),
        "train_receipt_path": str(receipt_path.resolve(strict=True)),
        "train_receipt_sha256": actual_receipt_sha,
        "train_receipt_schema": TRAIN_RECEIPT_SCHEMA,
        "train_receipt_tokenizer_sha256": receipt["tokenizer_sha256"],
        "target_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
        "seed": seed,
        "selection_policy": "sha256(seed + NUL + item_key_sha256), ascending; whole normalized documents",
        "requested_unique_utf8_bytes": byte_budget,
        "selected_unique_utf8_bytes": byte_count,
        "byte_budget_overshoot": byte_count - byte_budget,
        "selected_document_count": len(selected),
        "selected_documents": selected,
        "lockbox_access": "none; no lockbox path, receipt, or contents were opened by this tool",
        "residuals": RESIDUALS,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> str:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"manifest output is create-only: {path}")
    if not path.parent.is_dir() or path.parent.is_symlink():
        raise ValueError("manifest parent must already exist and may not be a symlink")
    data = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_train_bundle(manifest_path: Path, output_zip: Path) -> str:
    """Create a deterministic ZIP containing only pinned normalized train items."""
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("train manifest must be an existing, non-symlink file")
    if output_zip.exists() or output_zip.is_symlink():
        raise FileExistsError(f"train bundle output is create-only: {output_zip}")
    if not output_zip.parent.is_dir() or output_zip.parent.is_symlink():
        raise ValueError("bundle parent must already exist and may not be a symlink")
    manifest_bytes = manifest_path.read_bytes()
    try:
        value = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("train manifest is not valid UTF-8 JSON") from exc
    if (not isinstance(value, dict) or value.get("schema") != SCHEMA or
            value.get("label") != LABEL or value.get("data_role") != "train"):
        raise ValueError("bundle input must be an UNCLEAN train-role manifest")
    if value.get("lockbox_access", "").startswith("none") is False:
        raise ValueError("train manifest does not attest lockbox exclusion")

    train_root = Path(value.get("train_root", ""))
    receipt_path = Path(value.get("train_receipt_path", ""))
    if train_root.is_symlink() or not train_root.is_dir():
        raise ValueError("manifest train root is unavailable or is a symlink")
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("manifest train receipt is unavailable or is a symlink")
    if sha256_file(receipt_path) != value.get("train_receipt_sha256"):
        raise ValueError("manifest train receipt hash no longer matches")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("role") != "train" or receipt.get("schema_version") != TRAIN_RECEIPT_SCHEMA:
        raise ValueError("pinned source receipt is not the authorized train role")
    receipt_items = {item["item_key_sha256"]: item for item in receipt["items"]}
    selected = value.get("selected_documents")
    if not isinstance(selected, list) or not selected:
        raise ValueError("train manifest has no selected documents")

    files: list[tuple[str, bytes]] = []
    selected_bytes = 0
    seen: set[str] = set()
    for row in selected:
        if not isinstance(row, dict):
            raise ValueError("selected train item must be an object")
        item_key = row.get("item_key_sha256")
        if not isinstance(item_key, str) or item_key in seen or item_key not in receipt_items:
            raise ValueError("selected item is duplicate or absent from the pinned train receipt")
        seen.add(item_key)
        source = receipt_items[item_key]
        if (row.get("normalized_path") != source.get("normalized_path") or
                row.get("normalized_sha256") != source.get("normalized_sha256")):
            raise ValueError("selected item no longer matches the pinned train receipt")
        path = _safe_item_path(train_root, row["normalized_path"])
        data = path.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != row["normalized_sha256"]:
            raise ValueError(f"train item hash differs from its manifest: {row['normalized_path']}")
        if len(data) != row.get("utf8_bytes"):
            raise ValueError(f"train item byte count differs from its manifest: {row['normalized_path']}")
        data.decode("utf-8", errors="strict")
        archive_path = f"train/{row['normalized_path']}"
        files.append((archive_path, data))
        selected_bytes += len(data)
    if selected_bytes != value.get("selected_unique_utf8_bytes"):
        raise ValueError("selected train byte total differs from manifest")

    with zipfile.ZipFile(output_zip, mode="x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        info = zipfile.ZipInfo("train_manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o600 << 16
        archive.writestr(info, manifest_bytes)
        for name, data in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, data)
    return sha256_file(output_zip)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--byte-budget", type=int, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle-output", type=Path,
                        help="optional deterministic ZIP of the selected normalized train items")
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(args.train_root, args.receipt, args.receipt_sha256,
                                  args.byte_budget, args.seed)
        output_sha = write_manifest(args.output, manifest)
        bundle_sha = (write_train_bundle(args.output, args.bundle_output)
                      if args.bundle_output else None)
        print(json.dumps({
            "label": LABEL,
            "data_role": "train",
            "train_receipt_sha256": manifest["train_receipt_sha256"],
            "selected_unique_utf8_bytes": manifest["selected_unique_utf8_bytes"],
            "selected_document_count": manifest["selected_document_count"],
            "output": str(args.output),
            "output_sha256": output_sha,
            "bundle_output": str(args.bundle_output) if args.bundle_output else None,
            "bundle_sha256": bundle_sha,
        }, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
