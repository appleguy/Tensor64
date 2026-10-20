#!/usr/bin/env python3
"""Normalize pinned Common Pile v0.1 filtered JSONL.GZ rows for G1."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

REVISIONS = {
    "stackexchange_filtered": "c0ac7373830c688a43fc12d1988c4b19ccd884ab",
    "pubmed_filtered": "c156f0569a92d8f2edc33cebe1f72f7d3e1cae84",
    "pre_1929_books_filtered": "23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1",
}
RIGHTS = {
    "stackexchange_filtered": "Per-row license metadata is retained; the dataset card warns item metadata may be inaccurate.",
    "pubmed_filtered": "The card describes publisher-licensed PMC articles (CC BY, CC BY-SA, or CC0); retain per-row terms and verify item metadata.",
    "pre_1929_books_filtered": "Pre-1929 US publication is a public-domain candidate rule, not a per-work legal determination; verify item metadata and provenance.",
}


def _text(value):
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _as_text(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    return str(value)


def normalize_row(source: str, row: dict, shard: str, row_index: int = 1, revision: str | None = None):
    if source not in REVISIONS:
        raise ValueError(f"unsupported Common Pile source: {source}")
    metadata = row.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    text = _text(row.get("text"))
    if not text:
        return None
    raw_id = _as_text(row.get("id")) or hashlib.sha256(text.encode("utf-8")).hexdigest()
    repo = f"common-pile/{source}"
    rev = revision or REVISIONS[source]
    url = _as_text(metadata.get("url") or metadata.get("hathi_url") or metadata.get("ia_url") or metadata.get("text_file_url")) or ""
    license_value = metadata.get("license")
    if license_value is None:
        license_value = metadata.get("all_licenses")
    created = row.get("created") or row.get("added")
    date_value = metadata.get("year") or created
    title = metadata.get("title")
    source_group = f"{source}:{raw_id}"
    meta = {
        "source": source,
        "source_id": raw_id,
        "source_repo": repo,
        "source_revision": rev,
        "source_path": f"{source}/{Path(shard).name}",
        "origin_url": url,
        "license": _as_text(license_value),
        "date": _as_text(date_value),
        "title": _as_text(title),
        "language": _as_text(metadata.get("language")),
        "collection": source,
        "rights_note": RIGHTS[source],
    }
    return {"text": text, "id": f"{source}:{raw_id}", "source_group": source_group, "meta": meta}


def run(source: str, inputs: list[Path], output: Path, revision: str | None = None, max_rows: int = 0):
    if source not in REVISIONS:
        raise ValueError(f"unsupported Common Pile source: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    counts = {"examined": 0, "kept": 0, "rejected_empty": 0}
    with tmp.open("w", encoding="utf-8") as writer:
        for path in inputs:
            with gzip.open(path, "rt", encoding="utf-8") as source_file:
                for line in source_file:
                    counts["examined"] += 1
                    row = json.loads(line)
                    normalized = normalize_row(source, row, path.name, counts["examined"], revision)
                    if normalized is None:
                        counts["rejected_empty"] += 1
                    else:
                        writer.write(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n")
                        counts["kept"] += 1
                    if max_rows and counts["examined"] >= max_rows:
                        break
            if max_rows and counts["examined"] >= max_rows:
                break
    tmp.replace(output)
    print(json.dumps({"output": str(output), **counts}, sort_keys=True))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(REVISIONS), required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Pinned JSONL.GZ shard paths")
    parser.add_argument("--output", type=Path, required=True, help="Normalized JSONL for g1_screen_v1.py")
    parser.add_argument("--revision", help="Override the source's pinned revision")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional row limit for smoke runs; 0 means all")
    args = parser.parse_args()
    run(args.source, args.input, args.output, args.revision, args.max_rows)


if __name__ == "__main__":
    main()
