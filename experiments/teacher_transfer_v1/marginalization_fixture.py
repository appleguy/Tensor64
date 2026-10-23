#!/usr/bin/env python3
"""Marginalisation fixture: can a teacher's next-token distribution give exact conditionals for a REFINING student tokenizer
at every student position, including inside a teacher token, and how much does caching only the teacher's top-K cost?

Setting. The student vocabulary is a subset of the teacher's tokens, so every teacher token t has a context-free decomposition d(t)
into student pieces. At teacher boundary k the teacher gives p(t) over its vocabulary. For a student position that has already
emitted pieces `pre` of the next teacher token (pre = () at the boundary itself):
    P_s(u | pre) = sum_{t: d(t) starts with pre + (u,)} p(t) / sum_{t: len(d(t)) > len(pre), d(t) starts with pre} p(t).
Tokens with d(t) == pre ("END mass") would continue into the NEXT teacher token, whose distribution needs another teacher step; the
fixture reports that mass E (relative to all tokens matching pre) instead of guessing; the formula above renormalises without it.
The same cached p serves every position inside one teacher token: no extra teacher forward is needed.
Reported per group (boundary i=0, inside the token i>=1) for K in --topk: mean END mass E, captured fraction of the exact mass inside the
top-K, hit rate (actual student piece inside the truncated support), mean nll of the actual piece under exact vs truncated, mean total
variation between exact and truncated student distributions. Aggregates only; no text is written.
Python because the work is transformers + tokenizers; run with an env that has torch + transformers."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import token_bytes as bl_bytes  # noqa: E402


def build_decompositions(vocab_bytes: dict[int, bytes], encode_pieces) -> dict[int, tuple[int, ...]]:
    """vocab_bytes: teacher id -> bytes (only ids that should be mapped). encode_pieces(str) -> tuple of student ids.
    Tokens whose bytes are not valid UTF-8 are left unmapped (their mass is reported as `unmapped`)."""
    d = {}
    for i, b in vocab_bytes.items():
        try:
            s = b.decode("utf8")
        except UnicodeDecodeError:
            continue
        if s:
            d[i] = tuple(encode_pieces(s))
    return d


def build_prefix_index(d: dict[int, tuple[int, ...]]) -> dict[tuple[int, ...], np.ndarray]:
    tmp: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for t, pieces in d.items():
        for j in range(len(pieces) + 1):
            tmp[pieces[:j]].append(t)
    return {k: np.asarray(v, dtype=np.int64) for k, v in tmp.items()}


def marginal_next(p: np.ndarray, d: dict[int, tuple[int, ...]], index: dict, pre: tuple[int, ...], keep: np.ndarray | None = None):
    """Return (mass_by_next_piece: dict, end_mass, total_mass_matching_pre). `keep` = boolean mask over teacher ids (top-K truncation)."""
    idx = index.get(pre)
    if idx is None:
        return {}, 0.0, 0.0
    if keep is not None:
        idx = idx[keep[idx]]
    mass: dict[int, float] = defaultdict(float)
    end = 0.0
    n = len(pre)
    for t in idx:
        pt = float(p[t]); pcs = d[int(t)]
        if len(pcs) > n:
            mass[pcs[n]] += pt
        else:
            end += pt
    return dict(mass), end, end + sum(mass.values())


def _normalise(mass: dict[int, float]) -> dict[int, float]:
    z = sum(mass.values())
    return {k: v / z for k, v in mass.items()} if z > 0 else {}


def position_metrics(p, d, index, pre, actual, keeps: dict[int, np.ndarray]):
    """Metrics for one student position. `actual` = the student piece that really follows."""
    mass, end, tot = marginal_next(p, d, index, pre)
    ex = _normalise(mass)
    out = {"E": end / tot if tot > 0 else 0.0, "nll_exact": -math.log(ex[actual]) if ex.get(actual, 0) > 0 else float("inf")}
    z_ex = sum(mass.values())
    for K, keep in keeps.items():
        m2, _e2, _t2 = marginal_next(p, d, index, pre, keep)
        tr = _normalise(m2)
        support = set(ex) | set(tr)
        out[f"tv{K}"] = 0.5 * sum(abs(ex.get(u, 0.0) - tr.get(u, 0.0)) for u in support)
        out[f"hit{K}"] = 1.0 if tr.get(actual, 0.0) > 0 else 0.0
        out[f"nll{K}"] = -math.log(tr[actual]) if tr.get(actual, 0.0) > 0 else float("inf")
        out[f"cap{K}"] = sum(m2.values()) / z_ex if z_ex > 0 else 0.0
    return out


def main() -> None:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--revision-hash", required=True)
    ap.add_argument("--student-tokenizer", required=True, help="refining student tokenizer.json (subset of the teacher's tokens)")
    ap.add_argument("--set", action="append", required=True, help="jsonl with a 'text' field")
    ap.add_argument("--max-windows", type=int, default=6)
    ap.add_argument("--topk", default="32,64,128,256")
    ap.add_argument("--bos-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Ks = [int(x) for x in a.topk.split(",")]

    teacher = Tokenizer.from_file(str(Path(a.model_dir) / "tokenizer.json"))
    student = Tokenizer.from_file(a.student_tokenizer)
    tvocab = teacher.get_vocab()
    inv = {i: s for s, i in tvocab.items()}
    special = {i for i, t in teacher.get_added_tokens_decoder().items() if t.special}
    vb = {i: bl_bytes(s) for i, s in inv.items() if i not in special}
    pieces_cache = {}
    d = build_decompositions(vb, lambda s: student.encode(s, add_special_tokens=False).ids)
    index = build_prefix_index(d)
    V = max(inv) + 1

    texts = []
    for path in a.set:
        texts += [json.loads(l)["text"] for l in Path(path).read_text().splitlines() if l.strip()]
    texts = texts[: a.max_windows]
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=dtype).to(a.device).eval()
    bos = tvocab[a.bos_token]

    rows = {"boundary": [], "inside": []}; skipped_teacher_tokens = 0; unmapped_mass = []; teacher_tokens = 0
    for text in texts:
        enc = teacher.encode(text, add_special_tokens=False)
        tids = enc.ids
        tb = [bl_bytes(inv[i]) for i in tids]
        sids = student.encode(text, add_special_tokens=False).ids
        sb = [bl_bytes(student.id_to_token(i)) for i in sids]
        s_ends = list(itertools.accumulate(len(x) for x in sb)); s_idx = {e: j for j, e in enumerate(s_ends)}
        with torch.no_grad():
            logits = model(torch.tensor([[bos] + tids], device=a.device)).logits[0, :, :V].float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        pos = 0
        for k, b in enumerate(tb):
            end = pos + len(b)
            teacher_tokens += 1
            a_ok = (pos == 0) or (pos in s_idx); b_ok = end in s_idx
            if not (a_ok and b_ok):
                skipped_teacher_tokens += 1; pos = end; continue
            lo = 0 if pos == 0 else s_idx[pos] + 1
            pcs = sids[lo : s_idx[end] + 1]
            p = probs[k]
            order = np.argpartition(-p, max(Ks))[: max(Ks)]
            order = order[np.argsort(-p[order])]
            keeps = {}
            for K in Ks:
                m = np.zeros(V, dtype=bool); m[order[:K]] = True; keeps[K] = m
            unmapped_mass.append(1.0 - sum(p[t] for t in d))
            for i, u in enumerate(pcs):
                r = position_metrics(p, d, index, tuple(pcs[:i]), u, keeps)
                rows["boundary" if i == 0 else "inside"].append(r)
            pos = end

    def summ(rs):
        if not rs:
            return {"n": 0}
        out = {"n": len(rs), "E_mean": float(np.mean([r["E"] for r in rs])), "nll_exact_mean": float(np.mean([r["nll_exact"] for r in rs if math.isfinite(r["nll_exact"])]))}
        for K in Ks:
            fin = [r[f"nll{K}"] for r in rs if math.isfinite(r[f"nll{K}"])]
            out[f"top{K}"] = {"hit_rate": float(np.mean([r[f"hit{K}"] for r in rs])), "captured_mass_mean": float(np.mean([r[f"cap{K}"] for r in rs])),
                              "tv_mean": float(np.mean([r[f"tv{K}"] for r in rs])), "tv_p90": float(np.percentile([r[f"tv{K}"] for r in rs], 90)),
                              "nll_mean_when_hit": float(np.mean(fin)) if fin else None}
        return out

    res = {"model_dir": a.model_dir, "revision_hash": a.revision_hash, "student_tokenizer": a.student_tokenizer, "windows": len(texts), "dtype": a.dtype,
           "teacher_tokens": teacher_tokens, "teacher_tokens_skipped_boundary_mismatch": skipped_teacher_tokens, "mean_unmapped_teacher_mass": float(np.mean(unmapped_mass)) if unmapped_mass else None,
           "boundary": summ(rows["boundary"]), "inside_teacher_token": summ(rows["inside"]), "topk": Ks}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({g: {k: v for k, v in res[g].items() if k in ("n", "E_mean")} for g in ("boundary", "inside_teacher_token")}))


if __name__ == "__main__":
    main()
