#!/usr/bin/env python3
"""Read-only, bounded, symlink-safe inventory of candidate Tensor64 text sources.

Only directory entry metadata is inspected, never source contents. Labels are
supplied by caller; output intentionally omits private filenames and host paths.
No source is automatically assumed licensed or suitable for model training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import json
import os
from pathlib import Path
import sys

CATEGORIES = {
    ".txt": "text", ".md": "text", ".jsonl": "structured",
    ".json": "structured", ".csv": "structured", ".tsv": "structured",
    ".html": "markup", ".htm": "markup", ".xml": "markup",
    ".pdf": "document", ".epub": "document", ".djvu": "document",
    ".zip": "archive", ".tar": "archive", ".gz": "archive", ".zst": "archive",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".py": "code", ".c": "code", ".h": "code", ".rs": "code",
}
TOPICS = ("nintendo", "nes", "n64", "gameboy", "doom", "zelda", "pokemon",
          "pc", "windows", "mac", "amiga", "dos", "encyclopedia", "usenet",
          "geocities", "magazine", "power")


def inventory(root: Path, max_entries: int = 20000, max_depth: int = 7) -> dict:
    summary: dict = {
        "exists": root.is_dir(), "directories": 0, "files": 0,
        "symlinks_skipped": 0, "metadata_errors": 0, "bytes": 0,
        "categories": {}, "topics_from_paths": {},
        "truncated": False, "limitations": "Metadata-only; licenses, rights, extractability and unique token counts not established."
    }
    if not root.is_dir():
        return summary
    cats: Counter[str] = Counter()
    topics: Counter[str] = Counter()
    visited = 0
    # os.walk with followlinks=False plus pruning symlink directories. Never open files.
    for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
        depth = len(Path(current).relative_to(root).parts)
        if depth >= max_depth:
            dirs[:] = []
        kept = []
        for name in dirs:
            p = Path(current) / name
            if p.is_symlink():
                summary["symlinks_skipped"] += 1
            else:
                kept.append(name)
        dirs[:] = kept
        summary["directories"] += len(kept)
        for name in files:
            p = Path(current) / name
            visited += 1
            if visited > max_entries:
                summary["truncated"] = True
                dirs[:] = []
                break
            try:
                if p.is_symlink():
                    summary["symlinks_skipped"] += 1
                    continue
                st = p.stat(follow_symlinks=False)
            except OSError:
                summary["metadata_errors"] += 1
                continue
            summary["files"] += 1
            summary["bytes"] += st.st_size
            cats[CATEGORIES.get(p.suffix.lower(), "other")] += 1
            path_lower = str(p.relative_to(root)).lower()
            for topic in TOPICS:
                if topic in path_lower:
                    topics[topic] += 1
        if summary["truncated"]:
            break
    summary["categories"] = dict(sorted(cats.items()))
    summary["topics_from_paths"] = dict(sorted(topics.items()))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--max-entries", type=int, default=20000)
    ap.add_argument("--max-depth", type=int, default=7)
    ap.add_argument("--output", type=Path, help="create a new JSON summary; never overwrite")
    args = ap.parse_args(argv)
    if args.max_entries < 1 or args.max_depth < 1:
        ap.error("limits must be positive")
    results = {}
    for root in args.root:
        if "=" not in root:
            ap.error("--root needs LABEL=PATH")
        label, path = root.split("=", 1)
        if not label or not path or label in results:
            ap.error("nonempty and distinct labels required")
        results[label] = inventory(Path(path), args.max_entries, args.max_depth)
    payload = {
        "schema_version": "t64-source-inventory-v1",
        "inventory_date": dt.date.today().isoformat(),
        "sources": results,
        "admission_policy": "UNVERIFIED: source presence does not grant permission for pretraining, SFT, retrieval or publication.",
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as fh:
                fh.write(rendered)
        except OSError as exc:
            print(f"cannot create summary: {exc}", file=sys.stderr)
            return 2
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
