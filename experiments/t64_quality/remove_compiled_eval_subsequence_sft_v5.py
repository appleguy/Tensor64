#!/usr/bin/env python3
"""Rebuild immutable SFT v5 excluding later-turn exact locked eval question hits.

Input is SHA-pinned clean-source v4 and its SHA-pinned compiled-token audit.
Zero mutation to v4 or earlier checkpoints. The only changed bytes are omission
of complete contaminated documents and new document offsets.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import struct

V4_SHA = "a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163"
AUDIT_SHA = "8d3fe311a5a37f17b6c6d623a1b0a17516bc46004d35915ee99c759cb5c43a2e"
EVAL_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
EXCLUDED_DOCS = {
    "f66da087bf007fe204fcc970c8fdd09b26bde713071579f9d051e52f7a9510b6",
    "5c09d2165ebb7b889ec6e7878659dbc22b072f1d690197cba740ecbbb236fc3d",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_exclusions(audit_file: Path) -> set[str]:
    if audit_file.is_symlink() or sha(audit_file) != AUDIT_SHA:
        raise ValueError("Pinned exact-subsequence audit changed")
    report = json.loads(audit_file.read_text(encoding="utf-8"))
    if (report["schema"] != "t64-compiled-english-facts-eval-exact-subsequence-audit-v1"
            or report["corpus_manifest_sha256"] != V4_SHA
            or report["eval_fixture_sha256"] != EVAL_SHA
            or report["prompt_count"] != 48
            or report["unique_encoded_variants"] != 288
            or report["total_exact_hits"] != 6
            or report["distinct_docs_with_hits"] != 2
            or report["distinct_eval_ids_with_hits"] != ["EF128-002"]):
        raise RuntimeError("Compiled audit unexpectedly changed")
    scans = {(t["split"], t["family"]): t for t in report["scan_targets"]}
    if (len(scans) != 2 or scans[("train", "dialogue")]["positions_checked"] != 270420253
            or scans[("val", "dialogue")]["exact_hit_count"] != 0):
        raise RuntimeError("Expected complete training and validation scans")
    if any(h["split"] != "train" or h["family"] != "dialogue"
           or h["eval_id"] != "EF128-002" for h in report["exact_hits"]):
        raise RuntimeError("Unexpected source/split or locked eval ID")
    docs = {h["doc_sha256"] for h in report["exact_hits"]}
    if docs != EXCLUDED_DOCS:
        raise RuntimeError("Excluded document set changed")
    return docs


def verify_input(source: Path) -> dict:
    manifest = source / "build_manifest.json"
    if source.is_symlink() or not source.is_dir() or sha(manifest) != V4_SHA:
        raise ValueError("SFT v4 source manifest changed")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    for name, entry in metadata["files"].items():
        p = source / name
        if (p.is_symlink() or not p.is_file() or
                p.stat().st_size != entry["bytes"] or sha(p) != entry["sha256"]):
            raise ValueError("SFT v4 compiled source file changed: " + name)
    return metadata


def rebuild(source: Path, audit_file: Path, target: Path) -> dict:
    if target.exists() or target.is_symlink():
        raise FileExistsError("Output is create-only")
    exclusions = checked_exclusions(audit_file)
    old = verify_input(source)
    if shutil.disk_usage(target.parent).free < 8 * 1024**3:
        raise RuntimeError("Target volume below safe disk headroom")
    target.mkdir(mode=0o700, parents=False, exist_ok=False)
    counts = Counter()
    matched = set()
    for split in ("train", "val"):
        name = split + "_dialogue"
        source_tokens = source / (name + ".bin")
        source_mask = source / (name + ".assistant_mask.bin")
        source_spans = source / (name + ".doc_spans.jsonl")
        dest_tokens = target / (name + ".bin")
        dest_mask = target / (name + ".assistant_mask.bin")
        dest_spans = target / (name + ".doc_spans.jsonl")
        prev = position = 0
        with (source_tokens.open("rb") as tin,
              source_mask.open("rb") as minp,
              source_spans.open(encoding="utf-8") as idx,
              dest_tokens.open("xb") as tout,
              dest_mask.open("xb") as mout,
              dest_spans.open("x", encoding="utf-8") as iout):
            for line in idx:
                if not line.strip():
                    continue
                doc = json.loads(line)
                start, end = int(doc["start"]), int(doc["end"])
                targets = int(doc["assistant_target_tokens"])
                if start != prev or end <= start:
                    raise RuntimeError("Corrupt source document span")
                prev = end
                if doc["sha256"] in exclusions:
                    if split != "train" or doc["sha256"] in matched:
                        raise RuntimeError("Unexpected duplicate or validation exclusion")
                    matched.add(doc["sha256"])
                    counts["removed_docs"] += 1
                    counts["removed_positions"] += end - start
                    counts["removed_assistant_targets"] += targets
                    continue
                tin.seek(start * 2)
                minp.seek(start)
                tb = tin.read((end - start) * 2)
                mb = minp.read(end - start)
                if len(tb) != (end - start) * 2 or len(mb) != (end - start):
                    raise RuntimeError("Incomplete compiled source")
                if mb.count(1) != targets:
                    raise RuntimeError("Source assistant mask inconsistent with index")
                tout.write(tb); mout.write(mb)
                iout.write(json.dumps({
                    "start": position, "end": position + end - start,
                    "sha256": doc["sha256"], "all_tokens": end - start,
                    "assistant_target_tokens": targets,
                }, sort_keys=True) + "\n")
                position += end - start
                counts[split + "_docs"] += 1
                counts[split + "_assistant_targets"] += targets
            if prev != tin.seek(0, 2) // 2 or prev != minp.seek(0, 2):
                raise RuntimeError("Incomplete source index coverage")
        counts[split + "_tokens"] = position
    if matched != exclusions or counts["removed_docs"] != 2:
        raise RuntimeError("Did not remove exactly the two correct documents")

    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
             for p in sorted(target.iterdir())}
    # Retain all prior exclusions and split metadata, but do not claim semantic
    # independence; additional token-subsequence re-scan is a separate receipt.
    new = {
        **old,
        "files": files,
        "token_counts": {"dialogue:train": counts["train_tokens"],
                         "dialogue:val": counts["val_tokens"]},
        "docs_by_family_split": {"dialogue:train": counts["train_docs"],
                                 "dialogue:val": counts["val_docs"]},
        "newly_pinned_full_documents": counts["train_docs"] + counts["val_docs"],
        "assistant_target_tokens": (counts["train_assistant_targets"]
                                    + counts["val_assistant_targets"]),
        "source_compiled_sha256": V4_SHA,
        "source_compiled_eval_exact_subsequence_audit_sha256": AUDIT_SHA,
        "compiled_eval_exact_subsequence_excluded_document_sha256": sorted(exclusions),
        "compiled_eval_exact_subsequence_removed_docs": counts["removed_docs"],
        "compiled_eval_exact_subsequence_removed_positions": counts["removed_positions"],
        "compiled_eval_exact_subsequence_removed_assistant_targets": counts["removed_assistant_targets"],
        "compiled_eval_48prompt_rescan_complete": False,
        "semantic_near_dup_certified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_manifest = target / "build_manifest.json"
    out_manifest.write_text(json.dumps(new, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "schema": "t64-clean-SFT-compiled-subsequence-v5-build-v1",
        "manifest_sha256": sha(out_manifest),
        "parent_manifest_sha256": V4_SHA,
        "source_audit_sha256": AUDIT_SHA,
        "counts": dict(counts),
        "data_files_sha256_verified": len(files),
        "source_v4_preserved": True,
        "requires_independent_48prompt_rescan": True,
        "output": str(target),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(rebuild(args.source, args.audit, args.output), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
