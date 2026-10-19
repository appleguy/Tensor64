#!/usr/bin/env python3
"""Locked-eval exact-token-subsequence pass for a t64-document-superset-root-v1: sets holdout_flag bit1 on every document
containing any of the 48 locked English/facts prompts (288 frozen-tokenizer variants, same patterns as
audit_compiled_english_facts_eval_leakage_v1), then rewrites sidecar hashes and build_manifest.json (written last).
Method: chunked numpy rolling hash of 3 consecutive token ids, candidate positions verified against full needles; matches
crossing document boundaries are ignored. Exact BPE-token matching only: NOT paraphrase/semantic dedup.
Usage: g2_locked_eval_v1.py ROOT TOKENIZER_JSON [--family general]"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.t64_quality.eval_english_facts_checkpoint_v1 import EXPECTED_TOK_SHA, EXPECTED_EVAL_SHA, read_locked_fixture, sha256
from experiments.t64_quality.audit_compiled_english_facts_eval_leakage_v1 import frozen_tokenizer, patterns_for_prompts

def key3(a, b, c): return (a.astype(np.uint64) << np.uint64(26)) | (b.astype(np.uint64) << np.uint64(13)) | c.astype(np.uint64)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("tokenizer", type=Path); ap.add_argument("--family", default="general"); ap.add_argument("--chunk", type=int, default=1 << 22)
    a = ap.parse_args(); fam = a.family; root = a.root
    man = json.loads((root / "build_manifest.json").read_text())
    if man.get("schema") != "t64-document-superset-root-v1": sys.exit("not a superset root")
    tok = frozen_tokenizer(a.tokenizer)
    items = read_locked_fixture(REPO / "experiments/t64_quality/eval_english_facts_128_v1.jsonl")
    variants = patterns_for_prompts(items, tok)
    needles = [np.frombuffer(n, dtype="<u2").astype(np.int64) for n in variants]
    k3 = np.unique(np.array([key3(n[:1], n[1:2], n[2:3])[0] for n in needles], dtype=np.uint64))
    bytok = {}
    for n in needles: bytok.setdefault(int(key3(n[:1], n[1:2], n[2:3])[0]), []).append(n)
    binf = root / f"{fam}.bin"; ntok = binf.stat().st_size // 2  # plain reads, not mmap: keeps RSS flat
    S = np.load(root / f"{fam}.doc_spans.start.npy", mmap_mode="r"); L = np.load(root / f"{fam}.doc_spans.length.npy", mmap_mode="r")
    M = np.load(root / f"{fam}.doc_spans.metadata.npy", mmap_mode="r+")
    n = ntok; hits = set(); t0 = time.time(); occ = 0; cross = 0
    for lo in range(0, n - 2, a.chunk):
        hi = min(n, lo + a.chunk + 600)  # overlap so a needle starting in-chunk can be verified
        with binf.open("rb") as fh: x = np.fromfile(fh, dtype="<u2", count=hi - lo, offset=lo * 2).astype(np.int64); m = len(x) - 2
        if m <= 0: break
        k = key3(x[:m], x[1:m + 1], x[2:m + 2]); cand = np.nonzero(np.isin(k, k3))[0]
        cand = cand[cand < min(a.chunk, n - lo)]
        for c in cand:
            for nd in bytok[int(k[c])]:
                if c + len(nd) <= len(x) and np.array_equal(x[c:c + len(nd)], nd):
                    at = lo + int(c); d = int(np.searchsorted(S, at, side="right")) - 1
                    if at + len(nd) > int(S[d]) + int(L[d]): cross += 1; continue
                    occ += 1; hits.add(d)
        print(json.dumps({"scan_tokens": min(n, lo + a.chunk), "of": n, "hit_docs": len(hits), "s": round(time.time() - t0)}), flush=True)
    hd = np.array(sorted(hits), dtype=np.int64)
    if len(hd):
        f = M["holdout_flag"]; f[hd] = f[hd] | 2; M.flush()
    per = {"train": 0, "val": 0}
    if len(hd):
        v = (np.asarray(M["holdout_flag"][hd]) & 1).astype(bool); per = {"train": int((~v).sum()), "val": int(v.sum())}
    shas = np.fromfile(root / f"{fam}.doc_spans.sha256.bin", dtype=np.uint8).reshape(-1, 32) if (root / f"{fam}.doc_spans.sha256.bin").exists() else None
    uniq = sorted({shas[d].tobytes().hex() for d in hd}) if shas is not None else []
    (root / "locked_eval_hits.json").write_text(json.dumps({"doc_ordinals": hd.tolist(), "doc_sha256": uniq}, indent=1))
    del M
    man["locked_eval"] = {"schema": "t64-locked-eval-scan-v1", "exclusion_set_sha256": hashlib.sha256("\n".join(uniq).encode()).hexdigest(),
        "split_hit_counts": per, "total_hit_count": int(len(hd)), "scanner": "g2_locked_eval_v1.py", "eval_fixture_sha256": EXPECTED_EVAL_SHA, "tokenizer_sha256": EXPECTED_TOK_SHA,
        "prompt_count": len(items), "unique_encoded_variants": len(variants), "locked_eval_hit_count": per, "hit_docs_total": int(len(hd)),
        "distinct_hit_sha256": len(uniq), "exact_occurrences": occ, "cross_document_ignored": cross, "bit": 1, "hits_file": "locked_eval_hits.json",
        "semantic_or_paraphrase_disjointness_proven": False, "result": "HITS_FLAGGED" if len(hd) else "NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES"}
    files = {}
    for p in sorted(root.iterdir()):
        if p.name == "build_manifest.json": continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for b in iter(lambda: fh.read(8 << 20), b""): h.update(b)
        files[p.name] = h.hexdigest()
    man["files"] = files; man["registries"]["source_groups"]["sha256"] = files["groups.tsv"]
    (root / "build_manifest.json.tmp").write_text(json.dumps(man, indent=1, sort_keys=True)); (root / "build_manifest.json.tmp").replace(root / "build_manifest.json")
    print("LOCKED_EVAL", json.dumps(man["locked_eval"]))
if __name__ == "__main__": main()
