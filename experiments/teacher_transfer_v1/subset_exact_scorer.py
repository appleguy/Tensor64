#!/usr/bin/env python3
"""Phan-style scoring of text under OUR 8K segmentation with a teacher whose vocab contains our tokens.

Idea (Phan, Khisti, Ullrich arXiv 2512.14954, abstract-level only; paper body NOT read): if the student
vocabulary is (mostly) a subset of the teacher's, the teacher can score a student-segmented sequence
directly, giving the teacher's likelihood of the text under a NON-canonical segmentation. This module
implements the single-path version: P_teacher(this segmentation). It lower-bounds the byte-string
likelihood (the full marginal over all segmentations is NOT computed) and is exactly the "non-canonical
drift" check of plan A.4: drift = BPB(our segmentation) / BPB(teacher canonical tokenization).

How tokens are handled (the documented policy):
  exact      student vocab string is also a teacher vocab string -> mapped 1:1 to that teacher id.
  expanded   byte-level string absent from the teacher vocab -> replaced by the teacher's BPE pieces of
             those same bytes (teacher.model.tokenize, no pre-tokenizer). Bytes are preserved, so the
             scored byte string is identical; the likelihood is that of a (finer) valid teacher segmentation.
  dropped    special tokens (added_tokens special=true) absent from the teacher (e.g. <|pad|>): zero bytes, skipped
             and counted (the tokenizer never emits them on plain text).
Positions after an expanded token are conditioned on its pieces, so drift for the ~5% unmapped tokens
is measured, not assumed zero. Also reported per chunk of <=128 student tokens (each prefixed with [bos]):
  restricted-8K NLL  -log softmax over only the exact-mapped teacher ids, at exact positions (what an
                     8K-sliced head can express), vs the full-vocab NLL at the same positions;
  mass_in_slice      mean teacher probability mass on the exact-mapped ids;
  top32_mass         mean mass of the teacher's top-32 within that slice after renormalising.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import load_tokenizer, read_jsonl_texts, sha256_file, special_strings, token_bytes, vocab_strings  # noqa: E402

LN2 = math.log(2.0)


def _no_grad(fn):
    """Keep tokenizer/map imports usable without installing Torch."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        import torch
        with torch.no_grad():
            return fn(*args, **kwargs)
    return wrapped


@dataclass
class SubsetMap:
    student_strings: list[str]                      # index = student id
    exact: list[int]                                # student id -> teacher id or -1
    expansion: dict[int, list[int]] = field(default_factory=dict)   # non-exact byte-level -> teacher ids
    dropped: list[int] = field(default_factory=list)                # non-byte-level, absent from teacher
    teacher_token_bytes: dict[int, int] = field(default_factory=dict)  # teacher id -> byte length (as needed)
    mapped_teacher_ids: list[int] = field(default_factory=list)

    @property
    def vocab_size(self) -> int:
        return len(self.student_strings)

    def vocab_coverage(self) -> dict:
        n = self.vocab_size
        ne = sum(1 for x in self.exact if x >= 0)
        return {"student_vocab": n, "exact": ne, "exact_frac": ne / n, "expanded": len(self.expansion),
                "dropped": len(self.dropped)}


def build_map(student_json, teacher_json, teacher_tok=None) -> SubsetMap:
    sv = vocab_strings(student_json)
    sspecial = special_strings(student_json)
    tv = vocab_strings(teacher_json)
    teacher_tok = teacher_tok or load_tokenizer(teacher_json)
    n = max(sv.values()) + 1
    strings = [""] * n
    for s, i in sv.items():
        strings[i] = s
    m = SubsetMap(student_strings=strings, exact=[-1] * n)
    for i, s in enumerate(strings):
        if s == "":
            m.dropped.append(i)       # id unused in the student vocab (gap)
        elif s in tv:
            m.exact[i] = tv[s]
        elif s in sspecial or token_bytes(s) is None:
            m.dropped.append(i)
        else:
            m.expansion[i] = [t.id for t in teacher_tok.model.tokenize(s)]
    inv_t = {i: s for s, i in tv.items()}
    need = set(x for x in m.exact if x >= 0) | {t for v in m.expansion.values() for t in v}
    for t in need:
        b = token_bytes(inv_t[t])
        m.teacher_token_bytes[t] = len(b) if b is not None else 0
    m.mapped_teacher_ids = sorted(x for x in m.exact if x >= 0)
    return m


def expand_ids(m: SubsetMap, ids: list[int]) -> tuple[list[int], list[bool], int, int, int]:
    """student ids -> (teacher ids, is_exact flag per teacher id, n_exact, n_expanded, n_dropped)."""
    out, flag, ne, nx, nd = [], [], 0, 0, 0
    for i in ids:
        t = m.exact[i]
        if t >= 0:
            out.append(t); flag.append(True); ne += 1
        elif i in m.expansion:
            out.extend(m.expansion[i]); flag.extend([False] * len(m.expansion[i])); nx += 1
        else:
            nd += 1
    return out, flag, ne, nx, nd


@_no_grad
def score_chunk(model, m: SubsetMap, student_ids: list[int], bos_id: int, device="cpu", top_k: int = 32) -> dict:
    import torch
    tids, is_exact, ne, nx, nd = expand_ids(m, student_ids)
    ids = torch.tensor([[bos_id] + tids], device=device)
    logits = model(input_ids=ids).logits[0, :-1].float()          # predicts tids
    tgt = ids[0, 1:]
    lse = torch.logsumexp(logits, -1)
    tgt_logit = logits.gather(1, tgt[:, None])[:, 0]
    nll = lse - tgt_logit                                           # nats, full vocab
    flag = torch.tensor(is_exact, device=device)
    mapped = torch.tensor(m.mapped_teacher_ids, device=device)
    sl = logits[:, mapped]
    lse_sl = torch.logsumexp(sl, -1)
    # restricted NLL / mass only at exact positions (target is in the slice by construction)
    nll_res = lse_sl - tgt_logit
    mass = torch.exp(lse_sl - lse)
    k = min(top_k, sl.shape[1])
    top = torch.topk(sl, k, -1).values
    top_mass = torch.exp(torch.logsumexp(top, -1) - lse_sl)
    nbytes = sum(m.teacher_token_bytes[t] for t in tids)
    return {
        "nll_nats": nll.sum().item(), "bytes": nbytes, "teacher_tokens": len(tids),
        "student_tokens": len(student_ids), "n_exact": ne, "n_expanded": nx, "n_dropped": nd,
        "exact_pos": int(flag.sum()),
        "nll_full_exact_pos": nll[flag].sum().item() if flag.any() else 0.0,
        "nll_res_exact_pos": nll_res[flag].sum().item() if flag.any() else 0.0,
        "mass_sum": mass[flag].sum().item() if flag.any() else 0.0,
        "top_mass_sum": top_mass[flag].sum().item() if flag.any() else 0.0,
    }


def student_chunks(text: str, student_tok, n: int = 128) -> list[list[int]]:
    ids = student_tok.encode(text, add_special_tokens=False).ids
    return [ids[i:i + n] for i in range(0, len(ids), n)]


def run_docs(model, m: SubsetMap, student_tok, teacher_tok, docs: list[str], bos_id: int, device="cpu",
             chunk_tokens: int = 128) -> dict:
    import teacher_bpb
    agg = {k: 0.0 for k in ("nll_nats", "bytes", "teacher_tokens", "student_tokens", "n_exact", "n_expanded",
                            "n_dropped", "exact_pos", "nll_full_exact_pos", "nll_res_exact_pos", "mass_sum",
                            "top_mass_sum")}
    canon_bits = canon_bytes = seg_comp_bits = 0.0
    per_doc = []
    for t in docs:
        d_nll = d_bytes = 0.0
        d_canon = 0.0
        for ch in student_chunks(t, student_tok, chunk_tokens):
            r = score_chunk(model, m, ch, bos_id, device)
            for k in agg:
                agg[k] += r[k]
            d_nll += r["nll_nats"]; d_bytes += r["bytes"]
            # canonical teacher tokenization of the *same bytes* (window = the chunk's decoded text)
            text = bytes(b for i in ch for b in (token_bytes(m.student_strings[i]) or b"")).decode("utf-8", "replace")
            if len(text.encode()) == r["bytes"]:  # skip if a chunk splits a multibyte char (decode would differ)
                c = teacher_bpb.score_windows(model, teacher_tok, [text], bos_id, device)[0]
                canon_bits += c["nll_nats"] / LN2; canon_bytes += c["bytes"]; d_canon += c["nll_nats"]
                seg_comp_bits += r["nll_nats"] / LN2
        per_doc.append({"seg_bpb": d_nll / LN2 / d_bytes if d_bytes else float("nan"),
                        "canon_bpb": d_canon / LN2 / d_bytes if d_bytes else float("nan")})
    seg_bpb = agg["nll_nats"] / LN2 / agg["bytes"]
    cb = canon_bits / canon_bytes if canon_bytes else float("nan")
    seg_cmp = seg_comp_bits / canon_bytes if canon_bytes else float("nan")  # same chunks/bytes as canonical
    ep = max(agg["exact_pos"], 1)
    return {
        "coverage": {"student_tokens": int(agg["student_tokens"]), "exact_tokens": int(agg["n_exact"]),
                     "exact_token_frac": agg["n_exact"] / max(agg["student_tokens"], 1),
                     "expanded_tokens": int(agg["n_expanded"]), "dropped_tokens": int(agg["n_dropped"]),
                     "teacher_tokens_after_expansion": int(agg["teacher_tokens"])},
        "seg_bpb": seg_bpb, "canonical_bpb_on_comparable_chunks": cb, "comparable_bytes": canon_bytes,
        "seg_bpb_on_comparable_chunks": seg_cmp, "bytes": agg["bytes"],
        "drift_ratio": seg_cmp / cb if cb == cb else float("nan"),
        "exact_pos_full_nll_bits": agg["nll_full_exact_pos"] / LN2 / ep,
        "exact_pos_restricted_nll_bits": agg["nll_res_exact_pos"] / LN2 / ep,
        "mean_mass_in_slice": agg["mass_sum"] / ep, "mean_top32_mass_in_slice": agg["top_mass_sum"] / ep,
        "per_doc": per_doc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--student-tokenizer", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--set", required=True)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage-only", action="store_true", help="no model load; vocab/mapping report only")
    a = ap.parse_args()
    tj = Path(a.model_dir) / "tokenizer.json"
    ttok = load_tokenizer(tj)
    stok = load_tokenizer(a.student_tokenizer)
    m = build_map(a.student_tokenizer, tj, ttok)
    out = {"vocab_coverage": m.vocab_coverage(), "teacher_tokenizer_sha256": sha256_file(tj)}
    if not a.coverage_only:
        docs = read_jsonl_texts(a.set)
        if a.max_docs:
            docs = docs[:a.max_docs]
        model = teacher_bpb.load_hf_causal_lm(a.model_dir, a.dtype, a.device)
        out["set_sha256"] = sha256_file(a.set)
        out["result"] = run_docs(model, m, stok, ttok, docs, ttok.token_to_id("<|endoftext|>"), a.device)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "result"}, indent=1))


if __name__ == "__main__":
    main()
