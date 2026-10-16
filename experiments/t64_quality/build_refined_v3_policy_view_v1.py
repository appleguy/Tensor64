#!/usr/bin/env python3
"""Build the policy-exclusion list that turns english_facts_refined_v2 into the English-only `refined_v3` VIEW.

No re-tokenization and no new compiled binaries: the compiled refined_v2 `.bin` files stay untouched, and the
trainer reads them through the existing document-aware sampler with (a) the `reasoning` family (= 100% FineMath)
dropped from the mix and (b) the whole-document SHA list written here removed from the `general` family
(`train_t64cs.py --policy-exclusion-list`).  Runs on the Mac, where the normalized source text and an identical
copy of the compiled refined_v2 doc-span indexes live (manifest SHA verified).  Only the SHA list (private) and a
count-only receipt (repo) are produced.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_screen_pretrain_v1 as PS  # noqa: E402

ACQ = Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013")
CORP = ACQ / "compiled_english_facts_general_reasoning_v2"
REFINED_V2_MANIFEST_SHA = "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce"
SOURCES = {
    "cosmopedia0": ACQ / "normalized_250k_v3/cosmopedia0.jsonl",
    "dclm_edu0": ACQ / "normalized_250k_v3/dclm_edu0.jsonl",
    "fineweb_dedup0": ACQ / "normalized_250k_v3/fineweb_dedup0.jsonl",
    "wikipedia_en0": ACQ / "normalized_reference_math_sft_v3/wikipedia_en0.jsonl",
    "finemath0": ACQ / "normalized_reference_math_sft_v3/finemath0.jsonl",
}
SPLITS = ["train_general", "val_general", "train_reasoning", "val_reasoning"]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _work(args):
    ds, lines = args
    pass
    import json as _json
    out = []
    for l in lines:
        t = _json.loads(l)["text"]
        h = hashlib.sha256(t.encode()).hexdigest()
        out.append((h, PS.reasons(PS.features(t))))
    return ds, out


def chunks(ds, path, n=400):
    buf = []
    with path.open(encoding="utf-8") as f:
        for l in f:
            buf.append(l)
            if len(buf) >= n:
                yield ds, buf
                buf = []
    if buf:
        yield ds, buf


def gen_all():
    for ds, p in SOURCES.items():
        yield from chunks(ds, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if sha_file(CORP / "build_manifest.json") != REFINED_V2_MANIFEST_SHA:
        raise SystemExit("Mac compiled copy is not the pinned refined_v2")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    spans = {}
    span_sha = {}
    for s in SPLITS:
        p = CORP / f"{s}.doc_spans.jsonl"
        span_sha[s] = sha_file(p)
        with p.open() as f:
            for l in f:
                d = json.loads(l)
                spans[d["sha256"]] = (s, int(d["all_tokens"]))
    print("spans", len(spans), flush=True)
    t0 = time.time()
    per = collections.defaultdict(lambda: collections.Counter())      # (split, ds) -> counters
    byreason = collections.defaultdict(lambda: collections.Counter())  # (split, ds, reason) -> docs/tokens
    excluded = {"train": [], "val": []}
    ex_reason_rows = []
    seen = 0
    with mp.Pool(a.workers) as pool:
        for ds, rows in pool.imap_unordered(_work, gen_all(), chunksize=1):
            for h, rs in rows:
                if h not in spans:
                    per[("UNMAPPED", ds)]["docs"] += 1
                    continue
                split, tok = spans[h]
                k = (split, ds)
                per[k]["docs"] += 1
                per[k]["tokens"] += tok
                if split.endswith("general") and rs:
                    per[k]["excl_docs"] += 1
                    per[k]["excl_tokens"] += tok
                    for r in rs:
                        byreason[(split, ds, r)]["docs"] += 1
                        byreason[(split, ds, r)]["tokens"] += tok
                    excluded[split.split("_")[0]].append(h)
                    ex_reason_rows.append((h, split, ds, tok, ",".join(rs)))
                seen += 1
            if seen % 50000 < 400:
                print(seen, round(time.time() - t0), flush=True)
    for v in excluded.values():
        v.sort()
    lst = {"schema": "t64-policy-exclusion-list-v1", "rule_version": PS.RULE_VERSION,
           "corpus_manifest_sha256": REFINED_V2_MANIFEST_SHA,
           "train": {"general": excluded["train"]}, "val": {"general": excluded["val"]}}
    lp = a.out_dir / "policy_exclusions_refined_v3_v1.json"
    lp.write_text(json.dumps(lst, sort_keys=True, separators=(",", ":")) + "\n")
    with (a.out_dir / "policy_exclusion_reasons_v1.tsv").open("w") as f:
        for r in sorted(ex_reason_rows):
            f.write("\t".join(map(str, r)) + "\n")
    # ---- receipt (counts only) ----
    gen = {}
    for sp in ("train_general", "val_general"):
        tot = sum(v["tokens"] for k, v in per.items() if k[0] == sp)
        ex = sum(v.get("excl_tokens", 0) for k, v in per.items() if k[0] == sp)
        docs = sum(v["docs"] for k, v in per.items() if k[0] == sp)
        exd = sum(v.get("excl_docs", 0) for k, v in per.items() if k[0] == sp)
        gen[sp] = dict(docs=docs, tokens=tot, excluded_docs=exd, excluded_tokens=ex, kept_docs=docs - exd,
                       kept_tokens=tot - ex)
    rec = {
        "schema": "t64-refined-v3-policy-view-receipt-v1",
        "rule_version": PS.RULE_VERSION,
        "policy": "owner 2026-10-15: no code / mathematics / non-English in newly admitted training data",
        "parent_corpus": "english_facts_refined_v2", "parent_manifest_sha256": REFINED_V2_MANIFEST_SHA,
        "doc_span_file_sha256": span_sha,
        "source_file_sha256": {k: sha_file(p) for k, p in SOURCES.items()},
        "screen_module_sha256": sha_file(Path(PS.__file__)),
        "builder_sha256": sha_file(Path(__file__)),
        "exclusion_list_sha256": sha_file(lp),
        "exclusion_list_private_path": str(lp),
        "view_definition": "mix general=1.0 (reasoning family = FineMath dropped whole) + exclusion list removed from general train/val",
        "reasoning_family_dropped": {sp: dict(docs=sum(v["docs"] for k, v in per.items() if k[0] == sp),
                                              tokens=sum(v["tokens"] for k, v in per.items() if k[0] == sp))
                                     for sp in ("train_reasoning", "val_reasoning")},
        "general_family": gen,
        "general_by_dataset": {f"{k[0]}|{k[1]}": dict(v) for k, v in sorted(per.items()) if k[0].endswith("general")},
        "excluded_by_reason_any_match": {f"{k[0]}|{k[1]}|{k[2]}": dict(v) for k, v in sorted(byreason.items())},
        "unmapped_source_docs": {k[1]: v["docs"] for k, v in per.items() if k[0] == "UNMAPPED"},
        "heuristic_not_a_guarantee": True,
        "wall_seconds": round(time.time() - t0),
    }
    a.receipt.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps(gen, indent=1))


if __name__ == "__main__":
    main()
