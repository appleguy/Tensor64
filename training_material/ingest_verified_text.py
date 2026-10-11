#!/usr/bin/env python3
"""Tensor64 verified local-text ingestion. Safe default: metadata summary only.

Every input must have a source manifest entry, a matching frozen manifest lock,
a verified SHA-256 of the exact file, approved rights for intended use, and a
contained non-symlink path. A listed source outside these gates aborts the run.
Input map JSON: {"source_id": {"path": "relative/path.txt", "format": "text|jsonl"}}
No remote acquisition, no PDF/OCR, no training; ignores unlisted files.
JSONL accepts only {"text": "..."} records, not arbitrary secret metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

try:
    from .corpus_manifest import eligible, family_split, load_manifest, make_lock
except ImportError:
    from corpus_manifest import eligible, family_split, load_manifest, make_lock

MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_EXAMPLES = 200_000
SPACE = re.compile(r"\s+")


def safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("nonempty relative source path required")
    pieces = Path(relative).parts
    if any(p in ("..", ".", "") for p in pieces):
        raise ValueError("traversal components forbidden")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("input root is not a directory")
    current = root
    for name in pieces:
        current = current / name
        if current.is_symlink():
            raise ValueError("symlinks forbidden in source path")
    result = current.resolve(strict=True)
    if not result.is_relative_to(root) or not result.is_file():
        raise ValueError("source path escapes root or is not a file")
    return result


def rows(blob: bytes, fmt: str) -> list[str]:
    if len(blob) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds maximum byte bound")
    source = blob.decode("utf-8")
    if fmt == "text":
        if not source.strip():
            raise ValueError("empty text")
        return [source]
    if fmt != "jsonl":
        raise ValueError("format must be text or jsonl")
    lines = source.splitlines()
    if len(lines) > MAX_EXAMPLES:
        raise ValueError("too many JSONL rows")
    result = []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL row {i}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError(f"JSONL row {i}: object with text string required")
        if row["text"].strip():
            result.append(row["text"])
    if not result:
        raise ValueError("no nonempty text rows")
    return result


def validate_lock(manifest_rows: list[dict], lock_file: Path) -> None:
    if json.loads(lock_file.read_text(encoding="utf-8")) != make_lock(manifest_rows):
        raise ValueError("manifest lock mismatch")


def ingest(manifest: Path, lock: Path, root: Path, mapping: Path, use: str = "pretrain", tokenizer_path: Path | None = None) -> dict:
    source_records = load_manifest(manifest)
    validate_lock(source_records, lock)
    identities = {r["source_id"]: r for r in source_records}
    index = json.loads(mapping.read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not index:
        raise ValueError("nonempty source_id mapping required")
    tokenizer = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer
        if tokenizer_path.is_symlink() or not tokenizer_path.is_file():
            raise ValueError("tokenizer must be a regular file")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    token_count = 0
    seen_text: set[str] = set()
    family_hashes: dict[str, set[str]] = defaultdict(set)
    domains: Counter[str] = Counter()
    total_bytes = accepted_bytes = docs = 0
    examples = duplicates = 0
    by_family: dict[str, dict[str, Any]] = {}
    for sid in sorted(index):
        if sid not in identities:
            raise ValueError(f"source not in locked manifest: {sid}")
        record = identities[sid]
        if not eligible(record, use):
            raise ValueError(f"source not eligible for {use}: {sid}")
        spec = index[sid]
        if not isinstance(spec, dict) or set(spec) != {"path", "format"}:
            raise ValueError(f"invalid mapping schema: {sid}")
        path = safe_path(root, spec["path"])
        size = path.stat().st_size
        if size > MAX_SOURCE_BYTES:
            raise ValueError(f"source exceeds {MAX_SOURCE_BYTES} bytes: {sid}")
        blob = path.read_bytes()
        file_sha = hashlib.sha256(blob).hexdigest()
        if file_sha != record["artifact_sha256"]:
            raise ValueError(f"artifact digest mismatch: {sid}")
        decoded = rows(blob, spec["format"])
        family = record["source_family"]
        current = by_family.setdefault(family, {"sources": 0, "examples": 0,
                                                "duplicate_examples": 0, "unique_utf8_bytes": 0,
                                                "split": family_split(family)})
        current["sources"] += 1
        total_bytes += len(blob)
        docs += 1
        for text in decoded:
            examples += 1
            digest = hashlib.sha256(SPACE.sub(" ", text).strip().casefold().encode("utf-8")).hexdigest()
            if digest in seen_text:
                duplicates += 1
                current["duplicate_examples"] += 1
                continue
            seen_text.add(digest)
            family_hashes[family].add(digest)
            current["examples"] += 1
            utf_bytes = len(text.encode("utf-8"))
            accepted_bytes += utf_bytes
            current["unique_utf8_bytes"] += utf_bytes
            if tokenizer is not None:
                n = len(tokenizer.encode(text, add_special_tokens=False).ids)
                token_count += n
                current["unique_tokens"] = current.get("unique_tokens", 0) + n
    return {
        "schema_version": "t64-ingestion-summary-v1", "manifest_sha256": make_lock(source_records)["manifest_sha256"],
        "input_sources": docs, "raw_source_bytes": total_bytes, "text_examples": examples,
        "duplicate_text_examples": duplicates, "unique_text_examples": examples - duplicates,
        "unique_text_utf8_bytes": accepted_bytes, "token_count": token_count if tokenizer is not None else None,
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() if tokenizer_path is not None else None,
        "by_family": dict(sorted(by_family.items())),
        "admission_note": "Verified local source bytes and manifest declarations; rights/temporal claims still need content review. Exact token counts appear only when a pinned tokenizer is supplied.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--use", choices=("pretrain", "sft", "retrieval", "evaluation"), default="pretrain")
    ap.add_argument("--report", type=Path, help="create metadata-only report; never overwrite")
    ap.add_argument("--tokenizer", type=Path, help="optional pinned tokenizer.json, for exact unique-token counts")
    args = ap.parse_args(argv)
    try:
        result = ingest(args.manifest, args.lock, args.root, args.map, args.use, args.tokenizer)
        output = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.report:
            with args.report.open("x", encoding="utf-8") as out:
                out.write(output)
        print(output)
        return 0
    except (OSError, ValueError, KeyError, TypeError, UnicodeError, ImportError) as exc:
        print(f"ingestion failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
