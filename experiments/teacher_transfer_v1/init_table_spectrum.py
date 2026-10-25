#!/usr/bin/env python3
"""Real-table check for teacher-projected student initialisation (CPU, read-only).

Gathers the student-vocabulary rows of one teacher embedding table (exact vocabulary strings only),
fits a centred PCA basis to those rows, projects the UNCENTERED rows onto the top `width` components
(the conservative recipe of the 10-25 init-arms report) and reports energy shares. Frobenius energy
only: it says how much of the table a width-512 / rank-128 student can hold, not what the student's
loss will be. Labels: HOST (measured here), ANALYTIC; the teacher is whatever model dir is passed.

  python3 init_table_spectrum.py MODEL_DIR STUDENT_TOKENIZER.json TEACHER_TOKENIZER.json [--width 512]
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np


def energy_shares(matrix: np.ndarray, ranks: tuple[int, ...]) -> dict[int, float]:
    """Share of squared Frobenius norm held by the top-k singular directions, for each k."""
    s = np.linalg.svd(matrix, compute_uv=False).astype(np.float64)
    e = np.cumsum(s * s) / float((s * s).sum())
    return {int(k): float(e[min(k, e.size) - 1]) for k in ranks}


def pca_project(rows: np.ndarray, width: int) -> tuple[np.ndarray, dict[int, float]]:
    """Project uncentered rows on the top-`width` principal axes of the centred rows.

    Returns the projected table and the centred-variance share kept at 128/256/width.
    """
    x = rows.astype(np.float32)
    _, s, vt = np.linalg.svd(x - x.mean(axis=0, keepdims=True), full_matrices=False)
    var = (s.astype(np.float64) ** 2) / float((s.astype(np.float64) ** 2).sum())
    kept = {k: float(var[:k].sum()) for k in sorted({128, 256, width}) if k <= width}
    return x @ vt[:width].T, kept


def exact_rows(student_tok: dict, teacher_tok: dict) -> list[int]:
    """Teacher ids of the student vocabulary strings that exist in the teacher, in student order."""
    tv = dict(teacher_tok["model"]["vocab"])
    for a in teacher_tok.get("added_tokens", []):
        tv.setdefault(a["content"], a["id"])
    return [tv[s] for s in student_tok["model"]["vocab"] if s in tv]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("student_tokenizer")
    ap.add_argument("teacher_tokenizer")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1996)
    args = ap.parse_args()
    from safetensors import safe_open

    rows = exact_rows(json.load(open(args.student_tokenizer)), json.load(open(args.teacher_tokenizer)))
    path = sorted(glob.glob(args.model_dir + "/*.safetensors"))[0]
    with safe_open(path, framework="pt") as sf:
        names = [k for k in sf.keys() if k.endswith("embed_tokens.weight") and ".visual." not in k]
        table = sf.get_tensor(names[0]).float().numpy()
    gathered = table[np.asarray(rows)]
    proj, kept = pca_project(gathered, args.width)
    rng = np.random.default_rng(args.seed)
    ranks = (64, 128, 256)
    out = {
        "label": "HOST/ANALYTIC (energy shares, not model quality)",
        "model_dir": args.model_dir, "tensor": names[0], "table_shape": list(table.shape),
        "student_rows_mapped": len(rows), "teacher_width": int(table.shape[1]), "student_width": args.width,
        "input_centred_variance_kept": kept,
        "projected_table_rank_energy": energy_shares(proj, ranks),
        "random_gaussian_same_shape_rank_energy": energy_shares(
            rng.standard_normal(proj.shape).astype(np.float32), ranks),
        "random_seed": args.seed,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
