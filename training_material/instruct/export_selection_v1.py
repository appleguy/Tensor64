#!/usr/bin/env python3
"""Mac side: export a content-hash SELECTION (no text) of the accepted SmolTalk-origin dialogues of a screened candidate dir, so a
host that already holds the same pinned smol-smoltalk parquet (WRX80) can rebuild exactly those dialogues
(`build_selection_corpus_v1.py`) without any private text crossing the network.  Digest = first 24 hex of
sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False)) over the NFC/strip-normalised user/assistant messages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest24(messages) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()[:24]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-dir", type=Path, required=True)
    ap.add_argument("--source-prefix", default="smoltalk_train0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qa-receipt", type=Path)
    a = ap.parse_args()
    rep = a.candidate_dir / "filter_report.json"
    sel = {"schema": "t64-sft-content-hash-selection-v1", "source_prefix": a.source_prefix,
           "screen_report_sha256": hashlib.sha256(rep.read_bytes()).hexdigest(),
           "qa_receipt_sha256": hashlib.sha256(a.qa_receipt.read_bytes()).hexdigest() if a.qa_receipt else "",
           "refusal_rule_version": json.loads(rep.read_text()).get("refusal_rule_version")}
    for split in ("train", "heldout"):
        ds = []
        for line in (a.candidate_dir / f"{split}_clean_sft.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["source"].startswith(a.source_prefix):
                ds.append(digest24(r["messages"]))
        sel[split] = sorted(ds)
    a.out.write_text(json.dumps(sel, separators=(",", ":")) + "\n")
    print({k: (len(v) if isinstance(v, list) else v) for k, v in sel.items()})


if __name__ == "__main__":
    main()
