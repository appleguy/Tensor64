#!/usr/bin/env python3
"""Stage 0: materialise the protocol text sets and record bytes/token per tokenizer + set sha256.

Sets (plan A.4):
  fineweb_edu_eval_v1   400 FineWeb-Edu sample-10BT docs, rows 52000-52399 (outside the tokenizer-training
                        range, rows 0-24999, and the G1 train range, rows 60000+)
  wikitext103_test_v1   wikitext-103-raw test lines grouped into articles
  val_rescore_v1_text   OPTIONAL: seed-1996 n1024 val windows decoded to bytes. Needs the G1 shards that
                        live on WRX80; pass --val-text-jsonl when that file exists. Not producible on the Mac.
Every set is written as JSONL {"id","text"} so all models score identical byte strings.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import load_tokenizer, read_jsonl_texts, sha256_file  # noqa: E402

TITLE = re.compile(r"^ = [^=].* = \n$")


def group_wikitext(lines: list[str]) -> list[str]:
    docs, cur = [], []
    for ln in lines:
        if TITLE.match(ln) and cur:
            docs.append("".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        docs.append("".join(cur))
    return [d for d in docs if d.strip()]


def write_jsonl(path: Path, docs: list[str], prefix: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, t in enumerate(docs):
            f.write(json.dumps({"id": f"{prefix}{i}", "text": t}, ensure_ascii=False) + "\n")


def measure(tok, docs: list[str]) -> dict:
    ntok = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in docs)
    nb = sum(len(t.encode("utf-8")) for t in docs)
    return {"tokens": ntok, "bytes": nb, "bytes_per_token": round(nb / ntok, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/Volumes/NVM/Tensor64-Private/working/teacher_transfer_v1")
    ap.add_argument("--student-tokenizer", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--tokenizer", action="append", default=[], metavar="NAME=PATH", help="teacher tokenizer.json")
    ap.add_argument("--val-text-jsonl", default=None)
    a = ap.parse_args()
    work = Path(a.work)
    sets = work / "sets"
    raw = json.loads((sets / "wikitext103_test_lines_v1.json").read_text())
    fw = json.loads((sets / "fineweb_edu_eval_v1.json").read_text())
    out = {"fineweb_edu_eval_v1": [d for d in fw["docs"] if d.strip()],
           "wikitext103_test_v1": group_wikitext(raw["docs"] if isinstance(raw, dict) else raw)}
    if a.val_text_jsonl:
        out["val_rescore_v1_text"] = read_jsonl_texts(a.val_text_jsonl)
        shutil.copyfile(a.val_text_jsonl, sets / "val_rescore_v1_text.jsonl")
    toks = {"ours_8192": load_tokenizer(a.student_tokenizer)}
    for kv in a.tokenizer:
        n, p = kv.split("=", 1)
        toks[n] = load_tokenizer(p)
    rec = {"sets": {}, "tokenizer_sha256": {"ours_8192": sha256_file(a.student_tokenizer),
                                            **{kv.split("=", 1)[0]: sha256_file(kv.split("=", 1)[1]) for kv in a.tokenizer}}}
    for name, docs in out.items():
        p = sets / f"{name}.jsonl"
        if name != "val_rescore_v1_text":
            write_jsonl(p, docs, name + ":")
        rec["sets"][name] = {"path": str(p), "sha256": sha256_file(p), "docs": len(docs),
                             "bytes": sum(len(t.encode("utf-8")) for t in docs),
                             "per_tokenizer": {n: measure(t, docs) for n, t in toks.items()}}
    if "val_rescore_v1_text" not in out:
        rec["val_rescore_v1_text"] = "NOT BUILT: needs WRX80 G1 val shards; rerun with --val-text-jsonl"
    (work / "sets_manifest_v1.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
