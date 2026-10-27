#!/usr/bin/env python3
"""INDEPENDENT eval-contamination audit (different methods from the admission screens).

Admission screens used: exact normalised phrase + 8-gram (SFT, screen_existing_sft_v1.py), token-level exact
subsequence (48 locked prompts) and decoded 8-word Aho-Corasick windows (factual items).  This audit instead uses

  M1  13-gram / whole-unit exact match on a DIFFERENT normalisation (alnum words, no lowercasing loss of digits kept),
      eval units = question and question+correct-answer;
  M2  MinHash (128 perms, 3-word shingles, 32 bands x 4 rows) LSH + exact-Jaccard verification (>= 0.5) of every eval
      question against every SFT user turn (not run on pretraining windows: cost; M1+M3 only there);
  M3  question-paraphrase check: stop-word-free, suffix-stemmed content-word CONTAINMENT of the eval question in a user
      turn / window (>= 0.8 with >= 4 content words), and for QA units also the answer present in the same window.

Eval sets: 48 locked prompts, 600 MC factual items + 100 free-form (same questions) from factual_likelihood_v1.
Pure stdlib + numpy; run with any python3.  Flags are CANDIDATES for manual review, not proofs of leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NONW = re.compile(r"[^a-z0-9]+")
STOP = frozenset("a an the of and or to in on at for with by from as is are was were be been being it its this that these those "
                 "what which who whom whose when where why how do does did can could should would will shall may might must "
                 "i you he she we they me him her us them my your his our their not no yes if then than so such into about "
                 "over under between during before after above below up down out off again further once here there all any "
                 "both each few more most other some own same only very s t just".split())
P = (1 << 31) - 1
_rng = np.random.default_rng(20261016)
A = _rng.integers(1, P, size=128, dtype=np.uint64)[:, None]
B = _rng.integers(0, P, size=128, dtype=np.uint64)[:, None]


def words(s: str) -> list[str]:
    return NONW.sub(" ", s.lower()).split()


def stem(w: str) -> str:
    for suf in ("ing", "ies", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content(ws: list[str]) -> frozenset:
    return frozenset(stem(w) for w in ws if w not in STOP and len(w) > 2)


def shingles(ws, k=3):
    return {" ".join(ws[i:i + k]) for i in range(max(0, len(ws) - k + 1))}


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") % P


def minhash(sh: set) -> np.ndarray:
    if not sh:
        return np.full(128, P, dtype=np.uint64)
    x = np.array([h64(s) for s in sh], dtype=np.uint64)[None, :]
    return ((A * x + B) % np.uint64(P)).min(axis=1)


def bands(sig):
    return [(i, hash(sig[i * 4:(i + 1) * 4].tobytes())) for i in range(32)]


def load_eval():
    items = []
    for line in (REPO / "experiments/t64_quality/eval_english_facts_128_v1.jsonl").open():
        r = json.loads(line)
        items.append({"id": r["id"], "set": "locked48", "q": r["prompt"], "a": r.get("expected", "")})
    fl = REPO / "experiments/t64_quality/factual_likelihood_v1"
    seen = set()
    for line in (fl / "items_v1.jsonl").open():
        r = json.loads(line)
        items.append({"id": r["id"], "set": "fl600", "q": r["question"], "a": r["choices"][r["answer_index"]]})
        seen.add(r["id"])
    for line in (fl / "freeform_v1.jsonl").open():
        r = json.loads(line)
        items.append({"id": r["id"] + "_ff", "set": "fl100free", "q": r["question"], "a": r.get("reference", "")})
    for it in items:
        it["qw"] = words(it["q"]); it["aw"] = words(it["a"])
        it["qc"] = content(it["qw"]); it["qa_w"] = it["qw"] + it["aw"]
    return items


class Index:
    def __init__(self, items):
        self.items = items
        self.g13 = defaultdict(list)       # 13-gram -> item idx (units >=13 words)
        self.whole = defaultdict(list)     # whole unit (<13 words) -> idx
        self.lsh = defaultdict(list)
        self.inv = defaultdict(list)       # content stem -> item idx
        for i, it in enumerate(items):
            for unit in (it["qw"], it["qa_w"]):
                if len(unit) >= 13:
                    for j in range(len(unit) - 12):
                        self.g13[" ".join(unit[j:j + 13])].append(i)
                elif len(unit) >= 4:
                    self.whole[" ".join(unit)].append(i)
            if len(it["qw"]) >= 5:
                it["sh"] = shingles(it["qw"])
                for b in bands(minhash(it["sh"])):
                    self.lsh[b].append(i)
            for c in it["qc"]:
                self.inv[c].append(i)

    def check_text(self, ws: list[str], tag: str, require_answer: bool = False, use_minhash: bool = True):
        """Return list of (method, item_id, eval_set) hits for one user turn / window."""
        hits = []
        if len(ws) >= 13:
            for j in range(len(ws) - 12):
                for i in self.g13.get(" ".join(ws[j:j + 13]), ()):
                    hits.append(("M1_13gram", self.items[i]["id"], self.items[i]["set"]))
        if self.whole:
            text = " " + " ".join(ws) + " "
            for u, idxs in self.whole.items():
                if (" " + u + " ") in text:
                    for i in idxs:
                        hits.append(("M1_whole_unit", self.items[i]["id"], self.items[i]["set"]))
        if use_minhash and len(ws) >= 5:
            sh = shingles(ws)
            cand = set()
            for b in bands(minhash(sh)):
                cand.update(self.lsh.get(b, ()))
            for i in cand:
                it = self.items[i]
                jac = len(sh & it["sh"]) / max(1, len(sh | it["sh"]))
                if jac >= 0.5:
                    hits.append(("M2_minhash_jaccard>=0.5", it["id"], it["set"]))
        cs = content(ws)
        cnt = defaultdict(int)
        for c in cs:
            for i in self.inv.get(c, ()):
                cnt[i] += 1
        for i, n in cnt.items():
            it = self.items[i]
            if (len(it["qc"]) >= 4 and n / len(it["qc"]) >= 0.8) or (len(it["qc"]) == 3 and n == 3):
                ans_in = bool(it["aw"]) and (" " + " ".join(it["aw"]) + " ") in (" " + " ".join(ws) + " ")
                if require_answer and not ans_in:
                    continue
                hits.append(("M3_paraphrase_containment" + ("+answer" if ans_in else ""), it["id"], it["set"]))
        return hits


def audit_sft(idx, paths, out_rows, limit=0):
    stats = defaultdict(int)
    n = 0
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            n += 1
            if limit and n > limit:
                break
            seen_methods = set()
            for m in r["messages"]:
                if m["role"] != "user":
                    continue
                for h in idx.check_text(words(m["content"]), "sft"):
                    key = (h[0], h[1])
                    if key in seen_methods:
                        continue
                    seen_methods.add(key)
                    stats[h[0] + "|" + h[2]] += 1
                    out_rows.append({"corpus": "sft", "file": Path(p).name, "id": r.get("id"), "method": h[0], "eval_id": h[1],
                                     "eval_set": h[2], "user_snippet": m["content"][:160].replace("\n", " ")})
    stats["dialogues_scanned"] = n
    return dict(stats)


def pretrain_window_starts(n, win=60, stride=45):
 """Cover every word, including a non-stride-aligned tail."""
 if win<=0 or stride<=0:raise ValueError("invalid window parameters")
 if n<=0:return []
 starts=list(range(0,max(1,n-win+1),stride))
 tail=max(0,n-win)
 if starts[-1]!=tail:starts.append(tail)
 covered=0
 for s in starts:
  assert s<=covered, "unscanned word gap"
  covered=max(covered,min(n,s+win))
 assert covered==n, "unscanned document tail"
 return starts
def audit_pretrain(idx, srcs, keep_filter, frac, seed, out_rows, win=60, stride=45):
    rnd = random.Random(seed)
    stats = defaultdict(int)
    for p in srcs:
        for line in Path(p).open(encoding="utf-8"):
            if rnd.random() >= frac:
                continue
            text = json.loads(line)["text"]
            if not keep_filter(text):
                continue
            stats["docs_scanned"] += 1
            ws = words(text)
            stats["words_scanned"] += len(ws)
            for s in pretrain_window_starts(len(ws), win, stride):
                for h in idx.check_text(ws[s:s + win], "pre", require_answer=True, use_minhash=False):
                    stats[h[0] + "|" + h[2]] += 1
                    out_rows.append({"corpus": "pretrain", "file": Path(p).name, "method": h[0], "eval_id": h[1], "eval_set": h[2],
                                     "doc_sha": hashlib.sha256(text.encode()).hexdigest(), "window_snippet": " ".join(ws[s:s + win])[:200]})
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", action="append", default=[], help="train/heldout *_clean_sft.jsonl")
    ap.add_argument("--pretrain-source", action="append", default=[], help="normalized source jsonl")
    ap.add_argument("--policy-exclusions", type=Path, help="policy_exclusions_refined_v3_v1.json (docs listed are dropped from the sample)")
    ap.add_argument("--pretrain-frac", type=float, default=0.03)
    ap.add_argument("--sft-limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = load_eval()
    idx = Index(items)
    rows, rep = [], {"schema": "t64-independent-contamination-audit-v1",
                     "eval_items": {s: sum(1 for i in items if i["set"] == s) for s in ("locked48", "fl600", "fl100free")},
                     "methods": ["M1 13-gram/whole-unit", "M2 MinHash LSH + Jaccard>=0.5", "M3 content-word containment>=0.8 (+answer in window for pretraining)"]}
    if a.sft:
        rep["sft"] = audit_sft(idx, a.sft, rows, a.sft_limit)
        rep["sft_files_sha256"] = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.sft}
    if a.pretrain_source:
        banned = set()
        if a.policy_exclusions:
            d = json.loads(a.policy_exclusions.read_text())
            banned = set(d["train"]["general"]) | set(d["val"]["general"])
            rep["policy_exclusions_sha256"] = hashlib.sha256(a.policy_exclusions.read_bytes()).hexdigest()
        keep = (lambda t: hashlib.sha256(t.encode()).hexdigest() not in banned) if banned else (lambda t: True)
        rep["pretrain_sample_refined_v3"] = audit_pretrain(idx, a.pretrain_source, keep, a.pretrain_frac, 1996, rows)
        rep["pretrain_frac"] = a.pretrain_frac
    a.out.parent.mkdir(parents=True, exist_ok=True)
    (a.out.with_suffix(".flags_private.jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rep["flag_rows"] = len(rows)
    rep["flags_file_sha256"] = hashlib.sha256(a.out.with_suffix(".flags_private.jsonl").read_bytes()).hexdigest()
    rep["caveat"] = "candidates for manual review; lexical methods cannot certify semantic disjointness"
    a.out.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(rep, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
