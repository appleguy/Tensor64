#!/usr/bin/env python3
"""Read-only decode-search contamination screen of factual_likelihood_v1 candidates (WRX80 CPU, BelowNormal).

Decodes the uint16 token bins of the training corpora with the frozen 8K tokenizer, normalises text (lowercase, [a-z0-9] words),
and Aho-Corasick-matches per item: A = full normalised question (padded to word boundaries); B = question + correct answer;
W = every 8-word window of the question. Also screens against the 48 locked eval prompts.
Drop rule: see reason_hit(); or locked-prompt overlap (>= 6-word
substring either way, or >= 50% window overlap). Short templated questions (< 8 words) are never dropped on A alone.
Usage: screen... --candidates C.jsonl --tokenizer T --locked L.jsonl --corpus name=dir@file1,file2 ... --out hits.json
"""
import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, os.environ.get("FL_PYLIB", ""))

NONW = re.compile(r"[^a-z0-9]+")
W = 8


def norm(s):
    return " ".join(NONW.sub(" ", s.lower()).split())


def reason_hit(nwords, rec):
    """Drop rule per corpus: B hit; or A hit for >= 8-word questions; or >= 50% 8-word-window overlap for >= 12-word questions
    (shorter templated questions share their template phrase with unrelated text, so windows are not evidence there)."""
    return bool(rec["B"] or (nwords >= W and rec["A"]) or (nwords >= 12 and rec["wfrac"] >= 0.5))


def windows(words):
    return [" ".join(words[i:i + W]) for i in range(len(words) - W + 1)]


def build(items):
    import ahocorasick
    A = ahocorasick.Automaton()
    meta = {}
    for it in items:
        q = it["norm_question"]
        words = q.split()
        ans = norm(it["choices"][it["answer_index"]])
        pats = [("A", " " + q + " ", None), ("B", " " + q + " " + ans + " ", None)]
        for i, w in enumerate(windows(words)):
            pats.append(("W", " " + w + " ", i))
        for kind, p, idx in pats:
            lst = A.get(p, []) if p in A else []
            lst.append((it["id"], kind, idx))
            A.add_word(p, lst)
    A.make_automaton()
    return A


def scan_text(A, text, hits):
    for _, lst in A.iter(text):
        for iid, kind, idx in lst:
            hits.setdefault(iid, {"A": 0, "B": 0, "W": set()})
            if kind == "W":
                hits[iid]["W"].add(idx)
            else:
                hits[iid][kind] += 1


def scan_bin(A, tok, path, hits, chunk, overlap, log):
    import numpy as np
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(arr)
    t0 = time.time()
    starts = list(range(0, n, chunk))
    B = 16
    for bi in range(0, len(starts), B):
        seqs = [arr[s:min(n, s + chunk + overlap)].astype(np.int64).tolist() for s in starts[bi:bi + B]]
        for text in tok.decode_batch(seqs, skip_special_tokens=False):
            scan_text(A, " " + norm(text) + " ", hits)
        done = min(n, (bi + B) * chunk)
        log(f"{Path(path).name} {done / n:6.1%} tokens={done:,} elapsed={time.time() - t0:.0f}s")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--locked", required=True); ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=1_000_000)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)
    items = [json.loads(l) for l in open(a.candidates)]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    A = build(items)
    log(f"items={len(items)} patterns={len(A)}")
    per_corpus, allhits = {}, {}
    for spec in a.corpus:
        name, rest = spec.split("=", 1)
        d, files = rest.split("@", 1)
        hits, ntok = {}, 0
        for f in files.split(","):
            p = Path(d) / f
            ntok += scan_bin(A, tok, p, hits, a.chunk, 128, log)
        per_corpus[name] = (hits, ntok)
    # locked prompts
    locked = [json.loads(l)["prompt"] for l in open(a.locked)]
    nl = [norm(p) for p in locked]
    dropped, stats = {}, {}
    for it in items:
        q, words = it["norm_question"], it["norm_question"].split()
        nw = max(1, len(words) - W + 1)
        reasons = []
        for name, (hits, _) in per_corpus.items():
            h = hits.get(it["id"])
            if not h:
                continue
            frac = len(h["W"]) / nw if len(words) >= W else 0.0
            rec = {"A": h["A"], "B": h["B"], "wfrac": round(frac, 3)}
            stats.setdefault(it["id"], {})[name] = rec
            if reason_hit(len(words), rec):
                reasons.append(f"{name}:{'B' if h['B'] else 'A' if h['A'] and len(words) >= W else 'W'}")
        for j, p in enumerate(nl):
            pw = p.split()
            if (len(words) >= 6 and (f" {q} " in f" {p} " or (len(pw) >= 6 and f" {p} " in f" {q} "))) or \
               (len(words) >= W and len(pw) >= W and len(set(windows(words)) & set(windows(pw))) / nw >= 0.5):
                reasons.append(f"locked48:{j}")
        if reasons:
            dropped[it["id"]] = ";".join(reasons)
    summ = {"candidates": len(items), "tokens_scanned": {k: v[1] for k, v in per_corpus.items()},
            "dropped_total": len(dropped),
            "dropped_by_corpus": {k: sum(1 for r in dropped.values() if k in r) for k in list(per_corpus) + ["locked48"]},
            "any_A_hit_short_questions_not_dropped": sum(1 for i, it in enumerate(items) if len(it["norm_question"].split()) < W
                                                       and any(s.get("A") for s in stats.get(it["id"], {}).values())),
            "items_with_any_window_hit": sum(1 for s in stats.values() if any(c["wfrac"] > 0 for c in s.values()))}
    Path(a.out).write_text(json.dumps({"summary": summ, "dropped": [{"id": k, "reason": v} for k, v in dropped.items()], "stats": stats}, indent=1))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
