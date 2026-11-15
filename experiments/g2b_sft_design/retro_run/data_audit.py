#!/usr/bin/env python3
"""data_audit.py (M5 venv): long-run data audit helpers (b-913l8.8).
  p2dump  WORK        decode the P2 train docs of mix/train_instruct.bin to WORK/p2.jsonl (one doc per line)
  sample  WORK        100 seeded docs per source, decoded with the frozen tokenizer, heuristic flags -> WORK/sample.json
  bins    WORK        token 13-gram scan of every train/val bin vs eval items -> WORK/bins13.json
Layout under ~/b913l8: tokenizer.json, mix/*.bin, retro_admitted.jsonl, adm/<src>/admitted.jsonl, evals/*.jsonl; panels in WORK/evals."""
import sys, os, re, json, glob, collections
import numpy as np
from tokenizers import Tokenizer

H = os.path.expanduser("~/b913l8")
SEED, K = 1996, 100
tok = Tokenizer.from_file(f"{H}/tokenizer.json")
SRC = {"retro": f"{H}/retro_admitted.jsonl", **{n: f"{H}/adm/{n}/admitted.jsonl" for n in ("cosmopedia_v2", "fineweb_edu_dedup", "dclm_edu")}}

def instruct_docs(path=f"{H}/mix/train_instruct.bin"):
    a = np.memmap(path, dtype=np.uint16, mode="r")
    starts = np.flatnonzero(np.asarray(a) == 0)
    ends = np.append(starts[1:], len(a))
    return a, starts, ends

def p2dump(work):
    a, s, e = instruct_docs()
    print("p2 docs", len(s))
    with open(f"{work}/p2.jsonl", "w") as o:
        for i in range(0, len(s), 20000):
            batch = [a[s[j] + 1:e[j] - 1].tolist() if a[e[j] - 1] == 1 else a[s[j] + 1:e[j]].tolist() for j in range(i, min(i + 20000, len(s)))]
            for t in tok.decode_batch(batch, skip_special_tokens=False):
                o.write(json.dumps({"text": t}) + "\n")

STOP = set("the and of to a in is that it you for on with as are this be or at by from your have not can will if but they an all there when use up one so out what do get".split())
BOILER = re.compile(r"cookie|subscribe|click here|all rights reserved|privacy policy|terms of (use|service)|sign up|log ?in|share this|read more|related (posts|articles)|advertisement|leave a (comment|reply)|follow us|newsletter|copyright ©|©", re.I)
TAG = re.compile(r"</?[a-zA-Z][^>]{0,80}>")
URL = re.compile(r"https?://|www\.\S+\.")
def flags(t):
    f = []
    nonsp = [c for c in t if not c.isspace()]
    n = max(len(nonsp), 1)
    letters = sum(c.isalpha() for c in nonsp)
    nonascii_letters = sum(c.isalpha() and ord(c) > 127 for c in nonsp)
    ws = re.findall(r"[a-z']+", t.lower())
    stop = sum(w in STOP for w in ws) / max(len(ws), 1)
    if (nonascii_letters / max(letters, 1) > 0.05) or stop < 0.15 or letters / n < 0.6: f.append("non_english")
    if len(TAG.findall(t)) >= 3: f.append("html_tags")
    if len(re.findall(r"^\s*\|.*\|\s*$", t, re.M)) >= 3 or len(re.findall(r"\[[^\]]+\]\(http", t)) >= 2 or len(re.findall(r"^#{1,6} |^\*\*|^- \[", t, re.M)) >= 12: f.append("markdown_markup")
    if len(URL.findall(t)) >= 5: f.append("url_dense")
    if len(BOILER.findall(t)) >= 3: f.append("boilerplate_phrases")
    ls = [l.strip() for l in t.split("\n") if l.strip()]
    if len(ls) >= 6 and 1 - len(set(ls)) / len(ls) > 0.3: f.append("repeated_lines")
    if (n - letters - sum(c.isdigit() for c in nonsp)) / n > 0.30: f.append("symbol_heavy")
    if sum(c.isdigit() for c in nonsp) / n > 0.25: f.append("digit_heavy")
    if re.search(r"[-=_*#~+|]{12,}", t): f.append("ascii_art_rule")
    if len(t) < 300: f.append("very_short")
    return f

def sample(work):
    rng = np.random.default_rng(SEED)
    out = {}
    for name, path in {**SRC, "p2": f"{work}/p2.jsonl"}.items():
        lines = open(path, "rb").read().split(b"\n")
        lines = [l for l in lines if len(l) > 1]
        idx = sorted(rng.choice(len(lines), K, replace=False).tolist())
        docs = []
        for i in idx:
            raw = json.loads(lines[i])["text"]
            ids = tok.encode(raw, add_special_tokens=False).ids
            dec = tok.decode(ids, skip_special_tokens=False)
            docs.append({"line": i, "chars": len(raw), "tokens": len(ids), "roundtrip_exact": dec == raw, "flags": flags(dec), "head": dec[:300], "text": dec[:1500]})
        c = collections.Counter(x for d in docs for x in d["flags"])
        out[name] = {"n_lines": len(lines), "docs": docs, "flag_counts": dict(c), "any_flag": sum(bool(d["flags"]) for d in docs),
                     "roundtrip_exact": sum(d["roundtrip_exact"] for d in docs), "mean_tokens": float(np.mean([d["tokens"] for d in docs]))}
        print(name, len(lines), dict(c), out[name]["any_flag"], flush=True)
    json.dump(out, open(f"{work}/sample.json", "w"))

def eval_texts(work):
    files = [f"{H}/evals/{n}.jsonl" for n in ("fixed95_references", "loop_eval_questions95", "blind_screen_128_prompts", "panel391", "heldout200")] + sorted(glob.glob(f"{work}/evals/*.jsonl"))
    for f in files:
        for j, line in enumerate(open(f)):
            if not line.strip(): continue
            m = json.loads(line)
            q = m.get("question") or m.get("prompt") or ""
            yield os.path.basename(f), m.get("id", j), "question", q
            for k in ("answer", "neutral_reference", "ultra_reference", "source_passage"):
                if m.get(k):
                    yield os.path.basename(f), m.get("id", j), k, m[k]
                    yield os.path.basename(f), m.get("id", j), "q+" + k, q + " " + m[k]

def bins(work, N=13):
    P = np.uint64(1000003)
    pw = [P ** np.uint64(k) for k in range(N)]
    ev = {}
    for f, i, k, t in eval_texts(work):
        ids = np.array(tok.encode(t, add_special_tokens=False).ids, dtype=np.uint64)
        for j in range(len(ids) - N + 1):
            h = np.uint64(0)
            for q in range(N): h = h + ids[j + q] * pw[q]
            ev.setdefault(int(h), (f, str(i), k))
    keys = np.array(sorted(ev), dtype=np.uint64)
    print("eval token 13-grams", len(keys), flush=True)
    res = {}
    CH = 1 << 26
    for p in sorted(glob.glob(f"{H}/mix/*.bin")):
        a = np.memmap(p, dtype=np.uint16, mode="r")
        hits = []
        for off in range(0, len(a) - N + 1, CH - N + 1):
            c = np.asarray(a[off:off + CH]).astype(np.uint64)
            if len(c) < N: break
            h = np.zeros(len(c) - N + 1, dtype=np.uint64)
            for q in range(N): h += c[q:len(c) - N + 1 + q] * pw[q]
            pos = np.searchsorted(keys, h); pos[pos == len(keys)] = 0
            for j in np.flatnonzero(keys[pos] == h): hits.append((off + int(j), ev[int(h[j])]))
        docs = collections.defaultdict(list)
        for pos_, r in hits: docs[pos_].append(r)
        # collapse adjacent hits (same doc passage) into runs
        runs, last = [], -99
        for pos_, r in hits:
            if pos_ - last > 13 or not runs: runs.append([pos_, pos_, r])
            else: runs[-1][1] = pos_
            last = pos_
        ex = []
        for s, e, r in [x for x in runs if x[2][2] != "question"][:8] + [x for x in runs if x[2][2] == "question"][:3]:
            ex.append({"eval": r, "tokens": e - s + 13, "text": tok.decode(np.asarray(a[max(0, s - 20):e + 33]).tolist())[:400]})
        by = collections.Counter(f"{r[0]}:{'question' if r[2] == 'question' else 'answer_side'}" for _, r in hits)
        res[os.path.basename(p)] = {"tokens": int(len(a)), "ngram_hits": len(hits), "runs": len(runs), "by_eval_file": dict(by), "examples": ex}
        print(os.path.basename(p), len(hits), len(runs), dict(by), flush=True)
    json.dump(res, open(f"{work}/bins13.json", "w"), indent=1)

if __name__ == "__main__":
    {"p2dump": p2dump, "sample": sample, "bins": bins}[sys.argv[1]](sys.argv[2])
