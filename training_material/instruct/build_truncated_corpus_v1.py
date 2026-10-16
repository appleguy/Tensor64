#!/usr/bin/env python3
"""Concise (c96) variant of a SHA-pinned screened SFT candidate: every assistant turn is cut at the last paragraph/sentence boundary within
N tokens (frozen tokenizer; `build_selection_corpus_v1.truncate`), dialogues that cannot be cut cleanly are dropped, then compiled with the
document-disjoint v2 builder.  Pure truncation: no new text.  Inputs are the *_clean_sft.jsonl of a verified screened dir (SHA recorded)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_selection_corpus_v1 import FROZEN_8K_SHA, sha_file, truncate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True, help="dir with train_clean_sft.jsonl, heldout_clean_sft.jsonl, filter_report.json")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--truncate-assistant-tokens", type=int, default=96)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    if sha_file(a.tokenizer_dir / "tokenizer.json") != FROZEN_8K_SHA:
        raise SystemExit("not the frozen 8192 tokenizer")
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    a.work_dir.mkdir(parents=True)
    n = {"train_in": 0, "train_out": 0, "heldout_in": 0, "heldout_out": 0, "turns_truncated": 0}
    for split in ("train", "heldout"):
        with (a.src_dir / f"{split}_clean_sft.jsonl").open(encoding="utf-8") as f, (a.work_dir / f"{split}_clean_sft.jsonl").open("x", encoding="utf-8") as w:
            for line in f:
                r = json.loads(line); n[split + "_in"] += 1
                new, ok = [], True
                for m in r["messages"]:
                    if m["role"] != "assistant":
                        new.append(m); continue
                    t, cut = truncate(m["content"], tk, a.truncate_assistant_tokens)
                    if t is None:
                        ok = False; break
                    n["turns_truncated"] += int(cut)
                    new.append({"role": "assistant", "content": t})
                if ok:
                    r["messages"] = new
                    w.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"); n[split + "_out"] += 1
    train = a.work_dir / "train_clean_sft.jsonl"
    print("truncated", n, flush=True)
    from experiments.t64_quality.build_document_disjoint_corpus_v2 import build
    manifest = {"schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": FROZEN_8K_SHA, "require_source_groups": True,
                "source_files": [{"path": str(train), "sha256": sha_file(train), "family": "dialogue",
                                  "origin": f"c{a.truncate_assistant_tokens} truncation of screened dir {sha_file(a.src_dir / 'filter_report.json')[:16]}"}]}
    mp = a.work_dir / "source_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    rep = json.loads((a.src_dir / "filter_report.json").read_text())
    extra = {"english_only_no_code_screen": True, "math_exclusion_screen": True, "instruction_sft_only": True,
             "refusal_safety_persona_screen": bool(rep.get("refusal_rule_version")), "locked_eval_and_factual_items_screened": bool(rep.get("screen_script_sha256")),
             "screen_report_sha256": sha_file(a.src_dir / "filter_report.json"), "truncate_assistant_tokens": a.truncate_assistant_tokens,
             "owner_approval_for_gpu_training": False, "raw_source_rights_unreviewed": True, "locked_eval_semantic_overlap_verified": False,
             "note": "pure truncation of the verified S1 candidate; no generated text"}
    r = build(mp, a.tokenizer_dir, a.out, extra_manifest=extra)
    print(json.dumps({"train_tokens": r["token_counts"].get("dialogue:train"), "val_tokens": r["token_counts"].get("dialogue:val"),
                      "manifest_sha256": sha_file(a.out / "build_manifest.json"), **n}))


if __name__ == "__main__":
    main()
