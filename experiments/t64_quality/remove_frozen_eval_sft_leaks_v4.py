#!/usr/bin/env python3
"""Create-only, source-verified SFT v4 without frozen English/facts eval leaks.

Copied documents retain byte-identical uint16 token streams and assistant masks;
only complete contaminated document spans are excluded. Prior SFT v3 is immutable.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

V3_SHA = "28d171672cff2456a49d903f18ab492f57da7380727ad908b1704896453f5574"
TEST_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(source: Path, contamination: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing to modify existing output")
    if sha(source / "build_manifest.json") != V3_SHA:
        raise ValueError("SFT v3 receipt unexpectedly changed")
    old = json.loads((source / "build_manifest.json").read_text())
    for name, metadata in old["files"].items():
        p = source / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != metadata["bytes"] or sha(p) != metadata["sha256"]:
            raise ValueError("SFT v3 file hash failed: " + name)
    report = json.loads(contamination.read_text())
    if (report.get("final_sft_manifest_sha256") != V3_SHA or
            report.get("fixture_sha256") != TEST_SHA or
            report.get("final_sft_exact_matches") != 2 or
            report.get("final_sft_leaking_eval_ids") != ["EF128-045"]):
        raise ValueError("Leakage trace changed: fail closed")
    excluded = {r["document_sha256"] for r in report["source_matches"]
                if r["document_in_final_sft_v3"]}
    if len(excluded) != 2:
        raise ValueError("Expected exactly two distinct contaminated SFT documents")
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    file_hashes = {}
    for split in ("train", "val"):
        label = split + "_dialogue"
        src_tokens = source / (label + ".bin")
        src_mask = source / (label + ".assistant_mask.bin")
        src_idx = source / (label + ".doc_spans.jsonl")
        dst_tokens = output / (label + ".bin")
        dst_mask = output / (label + ".assistant_mask.bin")
        dst_idx = output / (label + ".doc_spans.jsonl")
        last = pos = 0
        with src_tokens.open("rb") as token_in, src_mask.open("rb") as mask_in, \
             src_idx.open(encoding="utf-8") as index_in, \
             dst_tokens.open("xb") as token_out, dst_mask.open("xb") as mask_out, \
             dst_idx.open("x", encoding="utf-8") as index_out:
            for line in index_in:
                entry = json.loads(line)
                start, end = int(entry["start"]), int(entry["end"])
                if start != last or not start < end:
                    raise ValueError("SFT v3 span continuity error")
                last = end
                doc_hash = entry["sha256"]
                if doc_hash in excluded:
                    counts["removed_docs"] += 1
                    counts["removed_" + split + "_docs"] += 1
                    counts["removed_token_positions"] += end - start
                    counts["removed_assistant_targets"] += int(entry["assistant_target_tokens"])
                    continue
                token_in.seek(start * 2)
                mask_in.seek(start)
                tokens = token_in.read((end - start) * 2)
                mask = mask_in.read(end - start)
                if len(tokens) != (end - start) * 2 or len(mask) != end - start:
                    raise ValueError("SFT v3 data was truncated")
                targets = int(entry["assistant_target_tokens"])
                if mask.count(1) != targets:
                    raise ValueError("SFT v3 assistant loss mask mismatch")
                token_out.write(tokens)
                mask_out.write(mask)
                index_out.write(json.dumps({
                    "start": pos, "end": pos + end - start,
                    "sha256": doc_hash, "assistant_target_tokens": targets,
                    "all_tokens": end - start,
                }, sort_keys=True) + "\n")
                pos += end - start
                counts[split + "_docs"] += 1
                counts[split + "_assistant_targets"] += targets
            if last != token_in.seek(0, 2) // 2 or last != mask_in.seek(0, 2):
                raise ValueError("SFT v3 source spans incomplete")
        counts[split + "_tokens"] = pos
    if counts["removed_docs"] != 2 or counts["removed_train_docs"] != 2 or counts["removed_val_docs"] != 0:
        raise RuntimeError("Expected exactly two removed train documents, zero val documents")
    if counts["removed_token_positions"] != 644:
        raise RuntimeError("Unexpected number of removed token positions")
    for file in sorted(output.iterdir()):
        file_hashes[file.name] = {"sha256": sha(file), "bytes": file.stat().st_size}
    updated = {**old}
    updated.update({
        "files": file_hashes,
        "token_counts": {"dialogue:train": counts["train_tokens"],
                         "dialogue:val": counts["val_tokens"]},
        "docs_by_family_split": {"dialogue:train": counts["train_docs"],
                                 "dialogue:val": counts["val_docs"]},
        "newly_pinned_full_documents": counts["train_docs"] + counts["val_docs"],
        "assistant_target_tokens": counts["train_assistant_targets"] + counts["val_assistant_targets"],
        "english_facts_eval_exact_prompt_disjoint": True,
        "english_facts_eval_fixture_sha256": TEST_SHA,
        "english_facts_eval_removed_docs": 2,
        "english_facts_eval_removed_token_positions": 644,
        "english_facts_eval_removed_document_sha256": sorted(excluded),
        "source_compiled_sha256": V3_SHA,
        "source_contamination_receipt_sha256": sha(contamination),
        "source_group_split_verified": True,
        "external_test_disjointness_screened": True,
        "external_test_exact_prompt_disjoint": True,
        "semantic_near_dup_certified": False,
        "near_duplicate_or_source_family_overlap_certified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    (output / "build_manifest.json").write_text(
        json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"schema": "t64-English-facts-eval-clean-SFT-v4",
            "output_manifest_sha256": sha(output / "build_manifest.json"),
            "source_sft_v3_sha256": V3_SHA,
            "count": dict(counts), "data_files_sha_verified": len(file_hashes),
            "output": str(output), "training_started": False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--contamination", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.source, a.contamination, a.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
