#!/usr/bin/env python3
"""Offline top-k KD cache from an UNTOUCHED teacher on our 8K segmentation (plan B v2).

Input: a window record written by `train_t64cs.py --kd-record DIR` (x.npy, y_len.npy, sha.npy). For every student window the
teacher sees [bos] + teacher_ids(window) (SubsetMap: exact ids 1:1, other byte-level student tokens replaced by the teacher's
pieces of the same bytes, specials dropped). At each student-token boundary the teacher's FULL next-token softmax is projected
onto our 8K ids by first piece (principal review a3f7a35): proj[t] = first student token of the student tokenisation of teacher
token t's bytes, target = scatter_add(softmax(full logits), proj); teacher tokens with no projection (specials) are dropped and
the target renormalised (their mass is reported as 1 - mass_in_proj). The target is cut to the top-K student ids, stored as
fp16 log-probs together with tail = 1 - sum(top-K probs) (see kd_loss_v1.py for the layout). Positions after a dropped student
token get valid=0.  Teacher gradients never exist (no_grad); nothing is trained.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from subset_exact_scorer import SubsetMap, build_map  # noqa: E402
from tt_common import load_tokenizer, sha256_file  # noqa: E402


# Policy choice to freeze with the cache manifest; placeholder until the floor is calibrated.
DEFAULT_MASS_FLOOR = 1e-3


def _no_grad(fn):
    """Load Torch only when a model operation is actually requested."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        import torch
        with torch.no_grad():
            return fn(*args, **kwargs)
    return wrapped


class Tables:
    """Vectorised SubsetMap: counts[s] teacher tokens per student id, flat/offs expansion table, slice <-> student ids."""

    def __init__(self, m: SubsetMap):
        n = m.vocab_size
        self.counts = np.zeros(n, dtype=np.int64)
        pieces = []
        for i in range(n):
            t = m.exact[i]
            if t >= 0:
                p = [t]
            elif i in m.expansion:
                p = list(m.expansion[i])
            else:
                p = []
            self.counts[i] = len(p)
            pieces.append(p)
        self.offs = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        self.flat = np.array([t for p in pieces for t in p], dtype=np.int64)
        ex = [(i, t) for i, t in enumerate(m.exact) if t >= 0]
        if len({t for _, t in ex}) != len(ex):
            raise ValueError("two student ids map to one teacher id; the slice -> student inverse is ambiguous")
        ex.sort(key=lambda p: p[1])
        self.slice_teacher = np.array([t for _, t in ex], dtype=np.int64)     # sorted teacher ids (== m.mapped_teacher_ids)
        self.slice_student = np.array([i for i, _ in ex], dtype=np.int64)

    def expand(self, x: np.ndarray):
        """student ids [n] -> (teacher ids [T], bound [n]) with bound[j] = teacher tokens consumed after student token j."""
        c = self.counts[x]
        cum = np.cumsum(c)
        total = int(cum[-1]) if len(cum) else 0
        if total:
            first = np.repeat(self.offs[x] - (cum - c), c)
            tids = self.flat[first + np.arange(total)]
        else:
            tids = np.zeros(0, dtype=np.int64)
        return tids, cum


def build_projection(m: SubsetMap, teacher_json, student_json, logits_dim: int) -> np.ndarray:
    """int64 [logits_dim]: teacher id -> first student id of the student tokenisation of that token's bytes, -1 for specials,
    ids beyond the tokenizer vocab (padded embeddings) and tokens whose bytes the student cannot tile."""
    from tt_common import token_bytes, vocab_strings
    tv = vocab_strings(teacher_json)
    sv = vocab_strings(student_json)
    stok = load_tokenizer(student_json)
    proj = np.full(logits_dim, -1, dtype=np.int64)
    inv_exact = {t: i for i, t in enumerate(m.exact) if t >= 0}
    for string, tid in tv.items():
        if tid >= logits_dim or token_bytes(string) is None:
            continue
        if tid in inv_exact:
            proj[tid] = inv_exact[tid]
        elif string in sv:
            proj[tid] = sv[string]
        else:
            pieces = stok.model.tokenize(string)
            if pieces:
                proj[tid] = pieces[0].id
    return proj


@_no_grad
def teacher_topk(model, tab: Tables, windows: list[np.ndarray], bos_id: int, k: int, proj: np.ndarray, student_vocab: int,
                 device="cpu", stats: dict | None = None, *, mass_floor: float = DEFAULT_MASS_FLOOR):
    """windows: list of student-id arrays. Returns list of (topi uint16 [n,k], topl float16 [n,k], tail float16 [n], valid bool [n]).
    topl are log-probs of the projected, renormalised target (so exp(topl).sum() + tail == 1) for usable positions.
    Positions with projectable mass below mass_floor are invalidated instead of treated as confident labels."""
    import torch
    exp = [tab.expand(w.astype(np.int64)) for w in windows]
    tmax = max(len(t) for t, _ in exp)
    ids = torch.full((len(windows), 1 + tmax), bos_id, dtype=torch.long)
    for r, (t, _) in enumerate(exp):
        ids[r, 1:1 + len(t)] = torch.from_numpy(t)
    logits = model(input_ids=ids.to(device)).logits
    pj = torch.from_numpy(proj).to(device)
    keep = pj >= 0
    pj_k = pj[keep]
    out = []
    for r, (t, bound) in enumerate(exp):
        w = windows[r]
        rows = logits[r, torch.from_numpy(bound).to(device)].float()          # logits index == teacher tokens consumed
        pr = torch.softmax(rows, dim=-1)[:, keep]                              # full softmax, projectable teacher tokens
        tgt = torch.zeros(pr.shape[0], student_vocab, device=device).index_add_(1, pj_k, pr)
        mass = tgt.sum(-1)
        tgt = tgt / mass.clamp_min(1e-12)[:, None]
        kk = min(k, student_vocab)
        top = torch.topk(tgt, kk, dim=-1)
        has_student = torch.from_numpy(tab.counts[w] > 0).to(device)
        low_mass = (mass < mass_floor) | (mass == 0)
        valid = has_student & ~low_mass
        topl = torch.log(top.values.clamp_min(1e-30))
        tail = (1.0 - top.values.sum(-1)).clamp_min(0.0)
        topi = top.indices
        if stats is not None:
            stats.setdefault("mass_floor", mass_floor)
            stats["pos"] = stats.get("pos", 0) + int(has_student.sum())
            stats["dropped_no_student_count"] = stats.get("dropped_no_student_count", 0) + int((~has_student).sum())
            stats["dropped_low_mass"] = stats.get("dropped_low_mass", 0) + int((has_student & low_mass).sum())
            stats["kept"] = stats.get("kept", 0) + int(valid.sum())
            stats["mass_in_proj_sum"] = stats.get("mass_in_proj_sum", 0.0) + float(mass[has_student].sum())
            stats.setdefault("mass_in_proj_samples", []).extend(mass[has_student][::16].cpu().tolist())
            stats["topk_mass_sum"] = stats.get("topk_mass_sum", 0.0) + float((1 - tail)[valid].sum())
            stats.setdefault("topk_mass_samples", []).extend((1 - tail)[valid][::16].cpu().tolist())
        out.append((topi.cpu().numpy().astype(np.uint16), topl.clamp(min=-1e4).half().cpu().numpy(),
                    tail.half().cpu().numpy(), valid.cpu().numpy()))
    return out


def mass_summary(stats: dict) -> dict:
    """Summarize sampled projectable mass values for the cache manifest."""
    samples = stats.get("mass_in_proj_samples", [])
    return {
        "mass_in_proj_p01": float(np.percentile(samples, 1)) if samples else None,
        "mass_in_proj_p05": float(np.percentile(samples, 5)) if samples else None,
        "mass_in_proj_p50": float(np.percentile(samples, 50)) if samples else None,
        "mass_in_proj_min": float(np.min(samples)) if samples else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--trainer-commit", default="", help="git commit of the trainer that wrote the record (pinned in meta.json)")
    ap.add_argument("--rows-per-batch", type=int, default=16)
    ap.add_argument("--max-micro", type=int, default=0, help="only the first N micro-batches (rate measurement); 0 = all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    a = ap.parse_args()
    import teacher_bpb
    tj = Path(a.model_dir) / "tokenizer.json"
    ttok = load_tokenizer(tj)
    m = build_map(a.student_tokenizer, tj, ttok)
    tab = Tables(m)
    bos = ttok.token_to_id("<|endoftext|>")
    model = teacher_bpb.load_hf_causal_lm(a.model_dir, a.dtype, a.device)
    logits_dim = model.get_output_embeddings().weight.shape[0]
    proj = build_projection(m, tj, a.student_tokenizer, logits_dim)
    student_vocab = m.vocab_size
    import hashlib
    proj_sha = hashlib.sha256(proj.tobytes()).hexdigest()
    weights_sha = hashlib.sha256()
    for f in sorted(Path(a.model_dir).glob("*.safetensors")):
        weights_sha.update(sha256_file(f).encode())
    stats: dict = {}
    x = np.load(a.record / "x.npy", mmap_mode="r")
    lens = np.load(a.record / "y_len.npy")
    sha = np.load(a.record / "sha.npy")
    nm = x.shape[0] if not a.max_micro else min(a.max_micro, x.shape[0])
    B, S = x.shape[1], x.shape[2]
    a.out.mkdir(parents=True, exist_ok=True)
    topi = np.lib.format.open_memmap(a.out / "topi.npy", mode="w+", dtype=np.uint16, shape=(nm, B, S, a.k))
    topl = np.lib.format.open_memmap(a.out / "topl.npy", mode="w+", dtype=np.float16, shape=(nm, B, S, a.k))
    tailm = np.lib.format.open_memmap(a.out / "tail.npy", mode="w+", dtype=np.float16, shape=(nm, B, S))
    valid = np.lib.format.open_memmap(a.out / "valid.npy", mode="w+", dtype=np.uint8, shape=(nm, B, S))
    np.save(a.out / "sha.npy", sha[:nm])
    t0, ntok = time.time(), 0
    for i in range(nm):
        rows = [(r, int(lens[i, r])) for r in range(B) if lens[i, r] > 1]
        for j in range(0, len(rows), a.rows_per_batch):
            part = rows[j:j + a.rows_per_batch]
            res = teacher_topk(model, tab, [np.asarray(x[i, r, :n]) for r, n in part], bos, a.k, proj, student_vocab, a.device, stats)
            for (r, n), (ti, tl, tt, v) in zip(part, res):
                topi[i, r, :n], topl[i, r, :n], tailm[i, r, :n], valid[i, r, :n] = ti, tl, tt, v
                ntok += n
        if (i + 1) % 50 == 0:
            print(f"[kd-cache] {i + 1}/{nm} micro-batches, {ntok / (time.time() - t0):,.0f} student tok/s", flush=True)
    for arr in (topi, topl, tailm, valid):
        arr.flush()
    meta = {"B": B, "S": S, "K": a.k, "n_micro": nm, "teacher_dir": str(a.model_dir), "teacher_tokenizer_sha256": sha256_file(tj),
            "student_tokenizer": str(a.student_tokenizer), "record": str(a.record), "vocab_coverage": m.vocab_coverage(),
            "student_tok_s": ntok / max(time.time() - t0, 1e-9), "target": "first-piece projection of the full teacher softmax",
            "temperature": 1.0, "teacher_weights_sha256": weights_sha.hexdigest(), "projection_sha256": proj_sha,
            "projection_coverage": float((proj >= 0).mean()), "trainer_commit": a.trainer_commit, "dtype": a.dtype,
            "record_meta": json.loads((a.record / "record_meta.json").read_text()) if (a.record / "record_meta.json").exists() else None,
            "mean_mass_in_proj": stats.get("mass_in_proj_sum", 0.0) / max(stats.get("pos", 0), 1),
            "dropped_no_student_count": stats.get("dropped_no_student_count", 0),
            "dropped_low_mass": stats.get("dropped_low_mass", 0), "kept": stats.get("kept", 0),
            **mass_summary(stats),
            "mass_floor": stats.get("mass_floor", DEFAULT_MASS_FLOOR),
            "mean_topk_mass": stats.get("topk_mass_sum", 0.0) / max(stats.get("kept", 0), 1),
            "median_topk_mass": float(np.median(stats["topk_mass_samples"])) if stats.get("topk_mass_samples") else None}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
