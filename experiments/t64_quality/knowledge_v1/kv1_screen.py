#!/usr/bin/env python3
"""knowledge_v1 contamination screen against the locked 48 prompts and the 700-item factual-likelihood set.

A document is DROPPED if, after normalisation (lowercase, alphanumerics only, whitespace tokens), it contains
  (a) any eval question/prompt verbatim as a contiguous word sequence (>=4 words), or
  (b) any 8-word window that occurs in an eval 'question', 'question + answer', or 'prompt + expected' string
      (MC: the correct choice; free-form: the reference).
General knowledge overlapping eval topics is not an issue; only verbatim eval items trigger a drop.
Usage: kv1_screen.py IN.jsonl OUT.jsonl DROPLOG.jsonl [--workers 10]
"""
from __future__ import annotations
import argparse, json, re
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os
EVAL_DIR = Path(os.environ.get("KV1_EVAL_DIR", str(HERE.parent)))
N = 8
_tok = re.compile(r"[a-z0-9]+")


def words(s: str):
    return _tok.findall(s.lower())


def load_eval(root: Path | None = None):
    root = root or EVAL_DIR
    strings = []  # (eval_id, kind, text)
    for l in (root / "eval_english_facts_128_v1.jsonl").open(encoding="utf8"):
        j = json.loads(l)
        strings += [(j["id"], "prompt48", j["prompt"]), (j["id"], "prompt48+expected", j["prompt"] + " " + j["expected"])]
    for l in (root / "factual_likelihood_v1" / "items_v1.jsonl").open(encoding="utf8"):
        j = json.loads(l)
        strings += [(j["id"], "mc_q", j["question"]),
                    (j["id"], "mc_q+answer", j["question"] + " " + j["choices"][j["answer_index"]])]
    for l in (root / "factual_likelihood_v1" / "freeform_v1.jsonl").open(encoding="utf8"):
        j = json.loads(l)
        strings += [(j["id"], "ff_q", j["question"]), (j["id"], "ff_q+ref", j["question"] + " " + j["reference"])]
    return strings


def build_index(strings):
    ngrams, exact = {}, {}
    for eid, kind, text in strings:
        w = words(text)
        for i in range(len(w) - N + 1):
            ngrams.setdefault(tuple(w[i:i + N]), (eid, kind))
        if kind in ("prompt48", "mc_q", "ff_q") and len(w) >= 4:
            exact.setdefault(len(w), {}).setdefault(tuple(w), (eid, kind))
    return ngrams, exact


_IDX = None


def _init():
    global _IDX
    _IDX = build_index(load_eval())


def check(text: str, idx=None):
    ngrams, exact = idx or _IDX
    w = words(text)
    for i in range(len(w) - N + 1):
        h = ngrams.get(tuple(w[i:i + N]))
        if h:
            return ("8gram",) + h
    for L, d in exact.items():
        if L >= N:
            continue  # covered by 8-gram test
        for i in range(len(w) - L + 1):
            h = d.get(tuple(w[i:i + L]))
            if h:
                return ("exact",) + h
    # exact for long questions is implied by an 8-gram hit; nothing more to do
    return None


def work(line):
    j = json.loads(line)
    return line, j, check(j["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("droplog"); ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    kept = dropped = 0
    by = {}
    with Pool(a.workers, initializer=_init) as pool, open(a.out, "w", encoding="utf8") as fo, \
            open(a.droplog, "w", encoding="utf8") as fd, open(a.inp, encoding="utf8") as fi:
        for line, j, hit in pool.imap(work, fi, chunksize=64):
            if hit is None:
                fo.write(line if line.endswith("\n") else line + "\n"); kept += 1
            else:
                dropped += 1
                by[hit[2]] = by.get(hit[2], 0) + 1
                by[hit[0]] = by.get(hit[0], 0) + 1
                fd.write(json.dumps({"key": j.get("title") or j.get("qid"), "match": hit[0], "eval_id": hit[1], "eval_kind": hit[2]}) + "\n")
    rep = {"input": a.inp, "kept": kept, "dropped": dropped, "dropped_by": by}
    Path(a.droplog + ".summary.json").write_text(json.dumps(rep, indent=1))
    print(rep)

if __name__ == "__main__":
    main()
