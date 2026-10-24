#!/usr/bin/env python3
"""Teacher-selection v3, tokenizer-compatibility axis (CPU only, no weights, no model call).

For each (teacher tokenizer, student tokenizer) pair on one fixed excerpt set, measure byte-aligned token-boundary agreement and
exact-string overlap. This is TOKEN-STRING PROJECTION and BOUNDARY ALIGNMENT, not marginalisation over teacher token sequences, and it
says nothing about probability mass: the projectable/excluded MASS needs teacher logits (MISSING until a resident scoring route exists).

Metrics (per pair, with a document-level bootstrap 95% CI for the two ratios):
  boundary_coverage             share of STUDENT token end offsets that are also TEACHER token end offsets (a student position whose
                                next-token distribution can be read from one teacher position);
  teacher_ends_kept             share of TEACHER token end offsets that are also student ends (teacher positions with a student twin);
  occ_exact / occ_exact_bytes   share of teacher token occurrences (and of text bytes) whose byte string is exactly one student vocab entry;
  vocab_exact                   count of student vocab byte strings that are exact teacher vocab entries;
  teacher_per_student_token     teacher tokens per student token on this text.
Python because the HF `tokenizers` library is the work (no Go/Rust equivalent in the fleet). Aggregates only; excerpts stay in Private.
Usage: tokenizer_compat_v3.py --texts common_train.jsonl --out result.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import sha256_file, token_bytes as bl_bytes  # noqa: E402

BYTE_TOK = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def sp_bytes(piece: str) -> bytes:
    m = BYTE_TOK.match(piece)
    return bytes([int(m.group(1), 16)]) if m else piece.replace("▁", " ").encode("utf8")


def piece_bytes(tok: Tokenizer, kind: str, ids, toks):
    out = []
    for i, p in zip(ids, toks):
        b = bl_bytes(tok.id_to_token(i)) if kind == "bytelevel" else sp_bytes(p)
        out.append(b if b is not None else b"")
    return out


def detect_kind(tok: Tokenizer, texts) -> str | None:
    for kind in ("bytelevel", "sp"):
        ok = True
        for t in texts[:25]:
            e = tok.encode(t, add_special_tokens=False)
            if b"".join(piece_bytes(tok, kind, e.ids, e.tokens)) != t.encode("utf8"):
                ok = False
                break
        if ok:
            return kind
    return None


def vocab_bytes(tok: Tokenizer, kind: str) -> set[bytes]:
    f = bl_bytes if kind == "bytelevel" else sp_bytes
    return {b for s in tok.get_vocab() if (b := f(s))}


def boot_ci(num: np.ndarray, den: np.ndarray, n=2000, seed=1996):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", action="append", required=True, help="LABEL=PATH[=PROXY note]")
    ap.add_argument("--student", action="append", required=True, help="LABEL=PATH")
    a = ap.parse_args()
    texts = [json.loads(l)["text"] for l in open(a.texts) if l.strip()]
    t0 = time.monotonic()
    studs = {}
    for s in a.student:
        k, p = s.split("=", 1)
        t = Tokenizer.from_file(p)
        studs[k] = dict(tok=t, path=p, sha=sha256_file(p), vb=vocab_bytes(t, "bytelevel"))
    res = dict(documents=len(texts), bytes=sum(len(t.encode("utf8")) for t in texts),
               students={k: dict(path=v["path"], sha256=v["sha"], vocab=v["tok"].get_vocab_size()) for k, v in studs.items()},
               teachers={}, method="token-string projection + byte-aligned boundary agreement; NOT marginalisation; no probability mass")
    for ts in a.teacher:
        parts = ts.split("=", 2)
        label, path = parts[0], parts[1]
        note = parts[2] if len(parts) > 2 else ""
        tt = Tokenizer.from_file(path)
        kind = detect_kind(tt, texts)
        row = dict(path=path, sha256=sha256_file(path), vocab=tt.get_vocab_size(), note=note, kind=kind, pairs={})
        if kind is None:
            row["status"] = "MISSING: round trip failed on the first 25 excerpts with both byte-level and sentencepiece decoding"
            res["teachers"][label] = row
            continue
        tvb = vocab_bytes(tt, kind)
        enc = []
        bad = 0
        for t in texts:
            e = tt.encode(t, add_special_tokens=False)
            pb = piece_bytes(tt, kind, e.ids, e.tokens)
            if b"".join(pb) != t.encode("utf8"):
                bad += 1
                enc.append(None)
            else:
                enc.append(pb)
        row["teacher_roundtrip_failed_docs"] = bad
        for sk, s in studs.items():
            n_s = np.zeros(len(texts)); n_al = np.zeros(len(texts)); n_t = np.zeros(len(texts))
            n_occ = np.zeros(len(texts)); n_occb = np.zeros(len(texts)); n_bytes = np.zeros(len(texts))
            for d, (t, pb) in enumerate(zip(texts, enc)):
                if pb is None:
                    continue
                raw = t.encode("utf8")
                te = set(itertools.accumulate(len(b) for b in pb))
                se_enc = s["tok"].encode(t, add_special_tokens=False)
                spb = [bl_bytes(s["tok"].id_to_token(i)) or b"" for i in se_enc.ids]
                assert b"".join(spb) == raw
                se = list(itertools.accumulate(len(b) for b in spb))
                n_s[d] = len(spb); n_t[d] = len(pb); n_al[d] = sum(e in te for e in se)
                n_occ[d] = sum(b in s["vb"] for b in pb); n_occb[d] = sum(len(b) for b in pb if b in s["vb"]); n_bytes[d] = len(raw)
            ok = n_t > 0
            S, A, T, O, OB, B = (x[ok] for x in (n_s, n_al, n_t, n_occ, n_occb, n_bytes))
            row["pairs"][sk] = dict(
                student_tokens=int(S.sum()), teacher_tokens=int(T.sum()), aligned_ends=int(A.sum()),
                boundary_coverage=float(A.sum() / S.sum()), boundary_coverage_ci95=boot_ci(A, S),
                teacher_ends_kept=float(A.sum() / T.sum()), teacher_ends_kept_ci95=boot_ci(A, T),
                occ_exact=float(O.sum() / T.sum()), occ_exact_bytes=float(OB.sum() / B.sum()),
                vocab_exact=int(sum(b in tvb for b in s["vb"])), vocab_checked=len(s["vb"]),
                teacher_per_student_token=float(T.sum() / S.sum()), bytes_per_student_token=float(B.sum() / S.sum()))
        res["teachers"][label] = row
    res["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for lab, row in res["teachers"].items():
        print(lab, row.get("kind"), "vocab", row["vocab"], row.get("status", ""))
        for sk, r in row["pairs"].items():
            print(f"  {sk:14s} cov {r['boundary_coverage']:.4f} {r['boundary_coverage_ci95'][0]:.4f}-{r['boundary_coverage_ci95'][1]:.4f}"
                  f"  teacher-kept {r['teacher_ends_kept']:.4f}  occ-exact {r['occ_exact']:.4f}  vocab {r['vocab_exact']}/{r['vocab_checked']}")


if __name__ == "__main__":
    main()
