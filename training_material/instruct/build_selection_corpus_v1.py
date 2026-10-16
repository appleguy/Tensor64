#!/usr/bin/env python3
"""WRX80 side: rebuild a screened SFT corpus from a content-hash SELECTION (export_selection_v1.py) over the host's local pinned
smol-smoltalk parquet shards, then compile it with the existing document-disjoint v2 builder and the frozen 8192 tokenizer.
Fails closed if any selected digest is not found exactly once.  No private text is read from the network.

Usage (repo root):  python training_material/instruct/build_selection_corpus_v1.py --selection SEL.json --parquet-dir DIR_WITH_train-0000x.parquet
                    --tokenizer-dir TOKENIZER_DIR --work-dir NEW_DIR --out COMPILED_DIR [--max-turns-chars N for the concise subset]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pyarrow.parquet as pq  # noqa: E402

from export_selection_v1 import digest24  # noqa: E402

FROZEN_8K_SHA = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
NONW = re.compile(r"[^a-z0-9]+")


def clean(s):
    return unicodedata.normalize("NFC", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


SENT = re.compile(r"(?<=[.!?])\s+")


def truncate(text: str, tk, limit: int):
    """Return (text, was_cut) cut at a paragraph (preferred) or sentence boundary within `limit` tokens; (None, _) if < 8 tokens fit."""
    if len(tk.encode(text).ids) <= limit:
        return text, False
    units = []
    for para in text.split("\n\n"):
        units.append((para, "\n\n"))
    out, used = "", False
    for u, sep in units:
        cand = (out + sep + u) if out else u
        if len(tk.encode(cand).ids) <= limit:
            out = cand; continue
        if not out:  # first paragraph alone too long: fall back to sentences
            for sn in SENT.split(u):
                cand = (out + " " + sn) if out else sn
                if len(tk.encode(cand).ids) <= limit:
                    out = cand
                else:
                    break
        break
    if len(tk.encode(out).ids) < 8 or not re.search(r"[.!?)\"']$", out.strip()):
        return None, True
    return out, True


def rows(parquet_dir: Path):
    for f in sorted(parquet_dir.glob("train-*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2048):
            for r in batch.to_pylist():
                msgs = []
                for m in r["messages"]:
                    t = clean(m["content"]) if isinstance(m.get("content"), str) else ""
                    if t:
                        msgs.append({"role": m["role"], "content": t})
                yield f.name, str(r.get("source") or ""), msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--parquet-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--truncate-assistant-tokens", type=int, default=0,
                    help="concise arm: cut every assistant turn at the last complete paragraph/sentence within N tokens (frozen tokenizer); "
                         "dialogues whose first unit alone exceeds N or leaves < 8 tokens are dropped. Pure truncation: no new text generated.")
    a = ap.parse_args()
    sel = json.loads(a.selection.read_text())
    want = {"train": set(sel["train"]), "heldout": set(sel["heldout"])}
    if a.work_dir.exists():
        raise SystemExit("work dir exists (create-only)")
    a.work_dir.mkdir(parents=True)
    found = {"train": set(), "heldout": set()}
    n = {"train": 0, "heldout": 0, "concise_dropped": 0, "turns_truncated": 0}
    tk = None
    if a.truncate_assistant_tokens:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    files = {s: (a.work_dir / f"{s}_clean_sft.jsonl").open("x", encoding="utf8") for s in ("train", "heldout")}
    for fname, sub, msgs in rows(a.parquet_dir):
        d = digest24(msgs)
        for split in ("train", "heldout"):
            if d in want[split]:
                if d in found[split]:  # exact duplicate row in the raw parquet: the screen kept one copy, so keep only the first
                    n["duplicate_rows_skipped"] = n.get("duplicate_rows_skipped", 0) + 1
                    continue
                found[split].add(d)
                if tk is not None:
                    new, ok = [], True
                    for m in msgs:
                        if m["role"] != "assistant":
                            new.append(m); continue
                        t, cut = truncate(m["content"], tk, a.truncate_assistant_tokens)
                        if t is None:
                            ok = False; break
                        n["turns_truncated"] += int(cut)
                        new.append({"role": "assistant", "content": t})
                    if not ok:
                        n["concise_dropped"] += 1
                        continue
                    msgs = new
                first = next(m["content"] for m in msgs if m["role"] == "user")
                key = hashlib.sha256(" ".join(NONW.sub(" ", first.lower()).split()).encode()).hexdigest()
                files[split].write(json.dumps({"id": "smoltalk_train0:" + d, "source": "smoltalk_train0/" + sub, "source_group": key,
                                               "messages": msgs, "assistant_only_loss": True}, ensure_ascii=False, sort_keys=True) + "\n")
                n[split] += 1
    for f in files.values():
        f.close()
    for split in ("train", "heldout"):
        if found[split] != want[split]:
            raise SystemExit(f"{split}: {len(want[split] - found[split])} selected digests not found in local parquet")
    train = a.work_dir / "train_clean_sft.jsonl"
    print("rebuilt", n, flush=True)
    if a.no_compile:
        return
    from experiments.t64_quality.build_document_disjoint_corpus_v2 import build
    if sha_file(a.tokenizer_dir / "tokenizer.json") != FROZEN_8K_SHA:
        raise SystemExit("not the frozen 8192 tokenizer")
    manifest = {"schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": FROZEN_8K_SHA, "require_source_groups": True,
                "source_files": [{"path": str(train), "sha256": sha_file(train), "family": "dialogue",
                                  "origin": "screen_existing_sft_v1 selection " + sel["screen_report_sha256"][:16]}]}
    mp = a.work_dir / "source_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    extra = {"english_only_no_code_screen": True, "math_exclusion_screen": True, "instruction_sft_only": True,
             "refusal_safety_persona_screen": bool(sel.get("refusal_rule_version")),
             "locked_eval_and_factual_items_screened": True,
             "selection_sha256": sha_file(a.selection), "screen_report_sha256": sel["screen_report_sha256"],
             "owner_approval_for_gpu_training": False, "raw_source_rights_unreviewed": True,
             "locked_eval_semantic_overlap_verified": False,
             "truncate_assistant_tokens": a.truncate_assistant_tokens or None,
             "note": "rebuilt from content-hash selection over the pinned local smol-smoltalk parquet"}
    rep = build(mp, a.tokenizer_dir, a.out, extra_manifest=extra)
    print(json.dumps({"train_tokens": rep["token_counts"].get("dialogue:train"), "val_tokens": rep["token_counts"].get("dialogue:val"),
                      "manifest_sha256": sha_file(a.out / "build_manifest.json")}))


if __name__ == "__main__":
    main()
