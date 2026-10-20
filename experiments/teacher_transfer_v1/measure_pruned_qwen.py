#!/usr/bin/env python3
"""Measure ours / ours-patched / pruned-Qwen tokenizers against the full Qwen tokenizer on the val sets.

Per set and tokenizer: UTF-8 bytes/token (original bytes), % tokens that are Qwen vocab strings, % tokens whose
(start,end) span also appears in Qwen's canonical segmentation of the same doc, % of Qwen pre-token chunks
(Qwen regex split, tokenized by each BPE model alone) segmented identically to Qwen, and the
subset_exact_scorer coverage (exact / expanded / dropped) of the vocab and of the tokens actually emitted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import load_tokenizer, read_jsonl_texts, sha256_file, vocab_strings  # noqa: E402
import subset_exact_scorer as sx  # noqa: E402


def measure(tok, qtok, qvocab: set[str], docs: list[str], smap, chunk_eval: bool) -> dict:
    inv = {i: s for s, i in tok.get_vocab().items()}
    ntok = nb = nin = nspan = nexact = nexp = ndrop = 0
    span_bytes = tot_bytes = 0
    chunk_cache: dict[str, tuple[bool, int]] = {}
    nchunk = nchunk_eq = bchunk = bchunk_eq = 0
    for t in docs:
        b = len(t.encode("utf-8"))
        e = tok.encode(t, add_special_tokens=False)
        qe = qtok.encode(t, add_special_tokens=False)
        qspans = set(qe.offsets)
        ntok += len(e.ids)
        nb += b
        nin += sum(1 for i in e.ids if inv[i] in qvocab)
        for off in e.offsets:
            if off in qspans:
                nspan += 1
                span_bytes += len(t[off[0]:off[1]].encode("utf-8"))
        tot_bytes += b
        _, _, ne, nx, nd = sx.expand_ids(smap, e.ids)
        nexact += ne; nexp += nx; ndrop += nd
        if chunk_eval:
            norm = qtok.normalizer.normalize_str(t) if qtok.normalizer else t
            for ch, _ in qtok.pre_tokenizer.pre_tokenize_str(norm):
                if ch not in chunk_cache:
                    mine = [x.value for x in tok.model.tokenize(ch)]
                    ref = [x.value for x in qtok.model.tokenize(ch)]
                    chunk_cache[ch] = (mine == ref, len(ch))
                eq, ln = chunk_cache[ch]
                nchunk += 1; nchunk_eq += eq
                bchunk += ln; bchunk_eq += ln * eq
    r = {"tokens": ntok, "bytes": nb, "bytes_per_token": round(nb / ntok, 4),
         "pct_tokens_in_qwen_vocab": round(100 * nin / ntok, 3),
         "pct_tokens_span_equal_qwen_canonical": round(100 * nspan / ntok, 3),
         "pct_bytes_in_span_equal_tokens": round(100 * span_bytes / tot_bytes, 3),
         "scorer_tokens_exact": nexact, "scorer_tokens_expanded": nexp, "scorer_tokens_dropped": ndrop}
    if chunk_eval:
        r["pct_chunks_equal_qwen"] = round(100 * nchunk_eq / nchunk, 3)
        r["pct_chunk_bytes_equal_qwen"] = round(100 * bchunk_eq / bchunk, 3)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--ours", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--qsub-dir", required=True)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=JSONL")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qtok = load_tokenizer(a.qwen)
    qvocab = set(vocab_strings(a.qwen))
    qd = Path(a.qsub_dir)
    toks = {"ours_8192": a.ours, "ours_patched_8192": str(qd / "ours_patched_8192.json")}
    for v in (8192, 12288, 16384):
        toks[f"pruned_qwen_{v}"] = str(qd / f"pruned_qwen_{v}.json")
    out = {"qwen_tokenizer_sha256": sha256_file(a.qwen),
           "tokenizer_sha256": {k: sha256_file(p) for k, p in toks.items()}, "sets": {}, "coverage": {}}
    maps = {k: sx.build_map(p, a.qwen, qtok) for k, p in toks.items()}
    out["coverage"] = {k: m.vocab_coverage() for k, m in maps.items()}
    for spec in a.set:
        name, path = spec.split("=")
        docs = read_jsonl_texts(path)
        res = {"set_sha256": sha256_file(path), "docs": len(docs),
               "qwen3.5_full": {"bytes_per_token": round(sum(len(d.encode()) for d in docs) /
                                sum(len(qtok.encode(d, add_special_tokens=False).ids) for d in docs), 4)}}
        for k, p in toks.items():
            res[k] = measure(load_tokenizer(p), qtok, qvocab, docs, maps[k], chunk_eval=k.startswith("pruned"))
        out["sets"][name] = res
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
