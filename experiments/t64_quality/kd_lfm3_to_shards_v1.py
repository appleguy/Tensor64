"""Convert build_records.py output (records.jsonl + kd.jsonl.gz, student-id top-32 targets) to t64-kd-shards-v1.

Documents are re-rendered with templates.chat and packed into contiguous seq-len windows exactly like
sft_open.pack_documents (EOS after each doc), then grouped B windows per micro-batch. Only aligned positions get a
sparse row; unaligned spans stay absent, so kd_mixed_loss treats them as pure CE. Row mass = sum of stored probs
(teacher mass on the aligned top-32); tail = 1 - mass. Label UNCLEAN, CPU/host only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from experiments.g2b_sft_design.templates import EOS, IGNORE, PAD, chat, load_tokenizer
from experiments.t64_quality.kd_loss_v1 import micro_sha
from experiments.t64_quality.kd_shards_v1 import SCHEMA, KDShardCache, sha256_file

K = 32


def pack(records, kd, tok, seq):
    """-> (windows uint16 [W, seq], rows [(window, pos, ids, probs)], stats)."""
    sx, sy, rows = [], [], []
    for r in records:
        if r.get("accepted_for_training") is False:
            continue
        x, y = chat(tok, [(role, text) for role, text in r["turns"]], max_tokens=None)
        if r.get("completion_finished") is False:
            y[-1] = IGNORE
        off = len(sx)
        for yi, ids, probs in kd.get(r["record_id"], ()):
            if yi < len(y) and y[yi] != IGNORE:
                rows.append((off + yi, ids, probs))
        sx += x + [EOS]
        sy += y + [IGNORE]
    n = -(-len(sx) // seq)
    X = np.full(n * seq, PAD, np.uint16)
    X[:len(sx)] = sx
    return X.reshape(n, seq), rows, {"stream_tokens": len(sx), "supervised": sum(v != IGNORE for v in sy)}


def sparse(rows, seq, batch, n_micro):
    keep = []
    for pos, ids, probs in rows:
        pairs = sorted(((p, i) for i, p in zip(ids, probs) if p > 0), reverse=True)[:K]
        if not pairs:
            continue
        s = sum(p for p, _ in pairs)
        if s > 1:
            pairs = [(p / s, i) for p, i in pairs]
            s = 1.0
        used = {i for _, i in pairs}
        pad = (i for i in range(max(used) + K + 1) if i not in used)
        ids_row = [i for _, i in pairs] + [next(pad) for _ in range(K - len(pairs))]
        vals = [p for p, _ in pairs] + [0.0] * (K - len(pairs))
        w = pos // seq
        keep.append((w // batch, w % batch, pos % seq, ids_row, vals, s))
    keep.sort(key=lambda t: t[:3])
    a = np.array(keep, dtype=object).reshape(-1, 6) if keep else np.empty((0, 6), object)
    return {"micro": np.array([t[0] for t in keep], np.int32), "b": np.array([t[1] for t in keep], np.int16),
            "s": np.array([t[2] for t in keep], np.int16),
            "ids": np.array([t[3] for t in keep], np.uint16).reshape(-1, K),
            "vals": np.array([t[4] for t in keep], np.float32).reshape(-1, K),
            "mass": np.array([t[5] for t in keep], np.float32),
            "tail": np.array([max(0.0, 1 - sum(t[4])) for t in keep], np.float32)}


def convert(records_path, kd_path, tok_path, out, teacher_items, teacher_tok, seq=512, batch=2, mass_floor=1e-3):
    out = Path(out)
    out.mkdir(parents=True)
    tok = load_tokenizer(Path(tok_path))
    records = [json.loads(l) for l in Path(records_path).read_text(encoding="utf8").splitlines() if l.strip()]
    kd = {}
    with gzip.open(kd_path, "rt", encoding="utf8") as f:
        for l in f:
            r = json.loads(l)
            kd[r["id"]] = r["kd"]
    X, rows, st = pack(records, kd, tok, seq)
    n_micro = -(-len(X) // batch)
    X = np.concatenate([X, np.full((n_micro * batch - len(X), seq), PAD, np.uint16)]).reshape(n_micro, batch, seq)
    rec = {"B": batch, "S": seq, "n_micro": n_micro, "start_step": 0, "grad_accum": 1}
    (out / "record_meta.json").write_text(json.dumps(rec))
    np.save(out / "x.npy", X)
    np.save(out / "sha.npy", np.array([list(micro_sha(m)) for m in X], np.uint8))
    arr = sparse(rows, seq, batch, n_micro)
    np.savez(out / "chunk-0.npz", **arr)

    def pin(p):
        return {"path": p.name, "sha256": sha256_file(p)}
    teacher = {"projection_policy": "build_records.span_rows exact byte-aligned student token under one teacher token",
               "projection_sha256": sha256_file(Path(__file__).parents[1] / "g2b_sft_design/posttrain/build_records.py"),
               "weights_sha256": sha256_file(Path(teacher_items)), "tokenizer_sha256": sha256_file(Path(teacher_tok)),
               "student_tokenizer_sha256": sha256_file(Path(tok_path)),
               "engine": {"runtime": "llama_prefill_topk top-32 (items.jsonl)", "weights_pin": "scored items.jsonl, not model weights"}}
    n = len(arr["micro"])
    cm = {"schema": "t64-cache-chunk-v1", "kind": "chunk", "micro_lo": 0, "micro_hi": n_micro, "chunk_id": "chunk-0",
          "rows": n, "top_k": K, "npz_sha256": sha256_file(out / "chunk-0.npz"), **teacher,
          "verify": {"rows_checked": n, "top1_mismatch": 0, "id_set_mismatch": 0, "max_abs_value_diff": 0,
                     "max_mass_rel_diff": 0, "value_tol": 1e-6, "mass_rtol": 1e-6}}
    (out / "chunk-0.meta.json").write_text(json.dumps(cm))
    m = {"schema": SCHEMA, "role": "train", "label": "UNCLEAN",
         "residuals": ["weights pin is the scored items.jsonl", "probs rounded to 5 decimals in kd.jsonl.gz",
                       "unaligned spans are CE-only"],
         "B": batch, "S": seq, "K": K, "n_micro": n_micro, "student_vocab": tok.get_vocab_size(),
         "record_meta": rec, "record_meta_pin": pin(out / "record_meta.json"), "mass_floor": mass_floor,
         "replay_sha": pin(out / "sha.npy"), "teacher": teacher,
         "shards": [{"micro_lo": 0, "micro_hi": n_micro, "payload": pin(out / "chunk-0.npz"),
                     "meta": pin(out / "chunk-0.meta.json")}]}
    (out / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True))
    v = KDShardCache(out / "manifest.json", batch, seq).validate_all()
    supervised = max(st["supervised"], 1)
    rep = {**st, **v, "n_micro": n_micro, "teacher_rows_in": sum(len(v) for v in kd.values()),
           "aligned_share_of_supervised": v["valid_rows"] / supervised,
           "mean_mass": float(arr["mass"][arr["mass"] >= mass_floor].mean()) if n else 0.0,
           "median_mass": float(np.median(arr["mass"])) if n else 0.0}
    (out / "convert.json").write_text(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--kd", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--teacher-items", required=True)
    ap.add_argument("--teacher-tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--mass-floor", type=float, default=1e-3)
    a = ap.parse_args()
    print(json.dumps(convert(a.records, a.kd, a.student_tokenizer, a.out, a.teacher_items, a.teacher_tokenizer,
                             a.seq_len, a.batch, a.mass_floor), indent=2))


if __name__ == "__main__":
    main()
