#!/usr/bin/env python3
"""Trace exact normalized locked-prompt overlaps to final SFT doc-span hashes.

SHA-validates original dialogue and final SFT. Emits fingerprints and split,
not private assistant transcript text. Read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

TEST_SHA = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5"
SOURCE_SHA = "af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e"
SFT_V3_SHA = "28d171672cff2456a49d903f18ab492f57da7380727ad908b1704896453f5574"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))


def canonical(s: str) -> str:
    return unicodedata.normalize("NFC", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def content_spans(messages: list[dict]) -> str:
    p = {"user": "User: ", "assistant": "Assistant: ", "system": "System: "}
    return "".join(p[m["role"]] + canonical(m["content"]) + "\n" for m in messages
                   if m.get("role") in p and canonical(m.get("content", "")))


def trace(source: Path, fixture: Path, sft: Path) -> dict:
    if sha(fixture) != TEST_SHA or sha(source) != SOURCE_SHA:
        raise RuntimeError("Raw input or frozen 48 test prompts mutated")
    if sha(sft / "build_manifest.json") != SFT_V3_SHA:
        raise RuntimeError("Compiled SFT v3 manifest SHA changed")
    targets = {norm(x["prompt"]): x["id"] for x in
               (json.loads(t) for t in fixture.read_text().splitlines() if t)}
    if len(targets) != 48:
        raise ValueError("Expected 48 unique normalized test prompts")
    live: dict[str, tuple[str, dict]] = {}
    for split in ("train", "val"):
        file = sft / (split + "_dialogue.doc_spans.jsonl")
        if file.is_symlink() or not file.is_file():
            raise RuntimeError("Missing final SFT index " + split)
        with file.open() as f:
            for line in f:
                row = json.loads(line)
                if row["sha256"] in live:
                    raise RuntimeError("Exact document repeated across SFT splits")
                live[row["sha256"]] = (split, row)
    matches = []
    with source.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            first = next((m.get("content") for m in row.get("messages", [])
                          if m.get("role") == "user" and isinstance(m.get("content"), str)), None)
            if first is None or norm(first) not in targets:
                continue
            digest = hashlib.sha256(content_spans(row["messages"]).encode("utf-8")).hexdigest()
            found = live.get(digest)
            matches.append({
                "eval_id": targets[norm(first)],
                "document_sha256": digest,
                "document_in_final_sft_v3": found is not None,
                "split": found[0] if found else None,
                "source_id_sha256": hashlib.sha256(str(row.get("id")).encode()).hexdigest(),
                "span_tokens": int(found[1]["all_tokens"]) if found else None,
            })
    return {
        "schema": "t64-english-facts-eval-final-sft-overlap-v1",
        "fixture_sha256": TEST_SHA, "original_sft_sha256": SOURCE_SHA,
        "final_sft_manifest_sha256": sha(sft / "build_manifest.json"),
        "final_sft_docs_scanned": len(live),
        "raw_exact_matches": len(matches),
        "final_sft_exact_matches": sum(m["document_in_final_sft_v3"] for m in matches),
        "final_sft_leaking_eval_ids": sorted({m["eval_id"] for m in matches if m["document_in_final_sft_v3"]}),
        "source_matches": matches, "semantic_near_duplicate_certified": False,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--sft", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Never overwrite an audit receipt")
    result = trace(a.source, a.fixture, a.sft)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
