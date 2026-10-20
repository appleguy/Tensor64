#!/usr/bin/env python3
"""Normalize pinned Common Corpus parquet rows for the existing G1 screen."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq

REVISION = "307910e4c5d040d6f318e6edf2a2b97849155771"
REPO = "PleIAs/common_corpus"
ALLOWED_OPEN_TYPES = {"open culture", "open science"}


def _text(value) -> str:
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _string(value):
    return None if value is None else str(value)


def _source_path(path: Path) -> str:
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if part == "common_corpus":
            return "/".join(parts[i + 1:])
    return path.name


def normalize_row(row: dict, shard: str, row_index: int, revision: str = REVISION):
    """Return a G1-normalized record or None when outside the requested slice."""
    open_type = _text(row.get("open_type"))
    language = _text(row.get("language"))
    language_type = _text(row.get("language_type"))
    collection = _text(row.get("collection"))
    try:
        word_count = int(row.get("word_count") or 0)
    except (TypeError, ValueError):
        word_count = 0
    if open_type.casefold() not in ALLOWED_OPEN_TYPES:
        return None
    if language.casefold() not in {"english", "en"} or language_type.casefold() != "written":
        return None
    if word_count < 1000:
        return None
    text = _text(row.get("text"))
    if not text:
        return None

    identifier = _string(row.get("identifier")) or ""
    source_id = identifier or hashlib.sha256(text.encode("utf-8")).hexdigest()
    origin_url = identifier if identifier.startswith(("http://", "https://")) else ""
    document_id = f"common_corpus:{source_id}"
    meta = {
        "source": "common_corpus",
        "source_id": source_id,
        "source_repo": REPO,
        "source_revision": revision,
        "source_path": shard,
        "origin_url": origin_url,
        "license": _string(row.get("license")),
        "date": _string(row.get("date")),
        "title": _string(row.get("title")),
        "language": language,
        "language_type": language_type,
        "collection": collection,
        "open_type": open_type,
        "rights_note": "Dataset card describes source data as public-domain or freely licensed; retain per-row license and verify item terms before any release.",
        "word_count": word_count,
        "token_count": row.get("token_count"),
    }
    return {"text": text, "id": document_id, "source_group": document_id, "meta": meta}


def run(inputs: list[Path], output: Path, max_rows: int = 0):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    counts = {"examined": 0, "kept": 0, "rejected_slice_or_empty": 0}
    with tmp.open("w", encoding="utf-8") as writer:
        for path in inputs:
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    counts["examined"] += 1
                    normalized = normalize_row(row, _source_path(path), counts["examined"])
                    if normalized is None:
                        counts["rejected_slice_or_empty"] += 1
                    else:
                        writer.write(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n")
                        counts["kept"] += 1
                    if max_rows and counts["examined"] >= max_rows:
                        break
                if max_rows and counts["examined"] >= max_rows:
                    break
            if max_rows and counts["examined"] >= max_rows:
                break
    tmp.replace(output)
    print(json.dumps({"output": str(output), **counts}, sort_keys=True))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Pinned parquet shard paths")
    parser.add_argument("--output", type=Path, required=True, help="Normalized JSONL for g1_screen_v1.py")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional row limit for smoke runs; 0 means all")
    args = parser.parse_args()
    run(args.input, args.output, args.max_rows)


if __name__ == "__main__":
    main()
