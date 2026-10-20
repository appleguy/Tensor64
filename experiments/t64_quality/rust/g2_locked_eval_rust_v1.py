#!/usr/bin/env python3
"""Run the Rust locked-eval token scan and keep Python root finalization semantics."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.t64_quality import g2_locked_eval_v1 as reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--family", default="general")
    ap.add_argument("--chunk", type=int, default=1 << 22)
    a = ap.parse_args()
    root = a.root; fam = a.family
    man = json.loads((root / "build_manifest.json").read_text())
    if man.get("schema") != "t64-document-superset-root-v1":
        raise SystemExit("not a superset root")
    tok = reference.frozen_tokenizer(a.tokenizer)
    items = reference.read_locked_fixture(REPO / "experiments/t64_quality/eval_english_facts_128_v1.jsonl")
    variants = reference.patterns_for_prompts(items, tok)
    needles = [np.frombuffer(v, dtype="<u2").astype(np.uint16).tolist() for v in variants]
    binf = root / f"{fam}.bin"
    ntok = binf.stat().st_size // 2
    S = np.load(root / f"{fam}.doc_spans.start.npy", mmap_mode="r")
    L = np.load(root / f"{fam}.doc_spans.length.npy", mmap_mode="r")
    M = np.load(root / f"{fam}.doc_spans.metadata.npy", mmap_mode="r+")
    a.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="locked-rust-", dir=a.scratch) as work:
        work = Path(work)
        start_path = work / "starts.i64"; length_path = work / "lengths.i64"
        np.asarray(S, dtype="<i8").tofile(start_path); np.asarray(L, dtype="<i8").tofile(length_path)
        needles_path = work / "needles.json"; needles_path.write_text(json.dumps(needles, separators=(",", ":")))
        result_path = work / "scan.json"
        start = time.perf_counter()
        subprocess.run([str(a.binary), "scan-locked", str(a.threads), str(binf), str(start_path), str(length_path),
                        str(needles_path), str(a.chunk), str(result_path)], check=True)
        scan_s = time.perf_counter() - start
        scan = json.loads(result_path.read_text())
    hd = np.asarray(scan["hits"], dtype=np.int64)
    if len(hd):
        M["holdout_flag"][hd] = M["holdout_flag"][hd] | 2
        M.flush()
    per = {"train": 0, "val": 0}
    if len(hd):
        val = (np.asarray(M["holdout_flag"][hd]) & 1).astype(bool)
        per = {"train": int((~val).sum()), "val": int(val.sum())}
    shas = np.fromfile(root / f"{fam}.doc_spans.sha256.bin", dtype=np.uint8).reshape(-1, 32) if (root / f"{fam}.doc_spans.sha256.bin").exists() else None
    uniq = sorted({shas[d].tobytes().hex() for d in hd}) if shas is not None else []
    (root / "locked_eval_hits.json").write_text(json.dumps({"doc_ordinals": hd.tolist(), "doc_sha256": uniq}, indent=1))
    del M
    man["locked_eval"] = {"schema": "t64-locked-eval-scan-v1", "exclusion_set_sha256": hashlib.sha256("\n".join(uniq).encode()).hexdigest(),
        "split_hit_counts": per, "total_hit_count": int(len(hd)), "scanner": "g2_locked_eval_v1.py", "eval_fixture_sha256": reference.EXPECTED_EVAL_SHA, "tokenizer_sha256": reference.EXPECTED_TOK_SHA,
        "prompt_count": len(items), "unique_encoded_variants": len(variants), "locked_eval_hit_count": per, "hit_docs_total": int(len(hd)),
        "distinct_hit_sha256": len(uniq), "exact_occurrences": int(scan["occ"]), "cross_document_ignored": int(scan["cross"]), "bit": 1, "hits_file": "locked_eval_hits.json",
        "semantic_or_paraphrase_disjointness_proven": False, "result": "HITS_FLAGGED" if len(hd) else "NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES"}
    files = {}
    for p in sorted(root.iterdir()):
        if p.name == "build_manifest.json": continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""): h.update(block)
        files[p.name] = h.hexdigest()
    man["files"] = files; man["registries"]["source_groups"]["sha256"] = files["groups.tsv"]
    tmp = root / "build_manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True)); tmp.replace(root / "build_manifest.json")
    result = {"schema": "t64-locked-eval-rust-v1", "tokens": ntok, "documents_hit": len(hd), "occurrences": int(scan["occ"]),
              "cross_document_ignored": int(scan["cross"]), "scan_seconds": round(scan_s, 3), "threads": a.threads, "result": man["locked_eval"]["result"]}
    print("LOCKED_EVAL_RUST", json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
