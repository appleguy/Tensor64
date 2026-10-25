#!/usr/bin/env python3
"""CPU-only SYNTHETIC/TOY probe: rank-r head with random vs projected token tables.

Does NOT load a teacher, train a Tensor64 model, predict final quality, or run GPU.
Run: python3 probe_init_toy.py --seed 1996
Requires: NumPy. All printed values are SYNTHETIC/TOY, not PHYS/EMU/SIM-TICK.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def lowrank_factors(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """B [V,r], A [r,d] with BA the best rank-r Frobenius approximation."""
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    k = min(rank, singular.size)
    root = np.sqrt(np.maximum(singular[:k], 0.0))
    return u[:, :k] * root[None, :], root[:, None] * vt[:k, :]


def project_rows(input_rows: np.ndarray, output_rows: np.ndarray,
                 student_width: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Joint-space PCA basis fitted ONLY to input rows, reused for output rows.

    Centering is a choice with risks for real teacher heads: this synthetic
    probe reports the retained input-row variance and does NOT prescribe a
    final production projector before a teacher-head geometry audit.
    """
    avg = input_rows.mean(axis=0, keepdims=True)
    centered = input_rows - avg
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:student_width].T
    var = float((singular[:student_width] ** 2).sum() / (singular ** 2).sum())
    return centered @ basis, (output_rows - output_rows.mean(0)) @ basis, var


def row_normalize(x: np.ndarray, norm: float = 1.0) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12) * norm


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    logits = logits.astype(np.float64)
    z = logits - logits.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(targets)), targets]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--vocab", type=int, default=96)
    ap.add_argument("--teacher-width", type=int, default=32)
    ap.add_argument("--student-width", type=int, default=16)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--positions", type=int, default=2048)
    args = ap.parse_args()
    if not (2 <= args.rank <= args.student_width < args.teacher_width):
        ap.error("Require 2 <= rank <= student_width < teacher_width")
    if args.vocab < 8 or args.positions < 1:
        ap.error("Require vocab >= 8 and positions >= 1")

    rng = np.random.default_rng(args.seed)
    # Teacher token-space geometry is invented; no checkpoint rows are used.
    # Create a low-intrinsic-rank table so the tested transfer has a signal.
    latent = rng.normal(size=(args.vocab, args.rank))
    latent = row_normalize(latent)
    teacher_basis = rng.normal(size=(args.rank, args.teacher_width))
    teacher_in = row_normalize(latent @ teacher_basis + .02 * rng.normal(
        size=(args.vocab, args.teacher_width)))
    teacher_out = row_normalize(np.roll(teacher_in, 1, axis=0) + .02 * rng.normal(
        size=teacher_in.shape))
    input_proj, output_proj, retained = project_rows(
        teacher_in, teacher_out, args.student_width)
    input_proj = row_normalize(input_proj)
    output_proj = row_normalize(output_proj)
    b_proj, a_proj = lowrank_factors(output_proj, args.rank)

    # Fair architectural control: both use separate input and rank-r output.
    input_random = row_normalize(rng.normal(size=input_proj.shape))
    output_random = row_normalize(rng.normal(size=output_proj.shape))
    b_random, a_random = lowrank_factors(output_random, args.rank)

    # Frozen tiny trunk: x plus a weak deterministic residual. Crucially,
    # the same frozen W is used for both arms. This is NOT an N64 transformer.
    frozen_w = rng.normal(size=(args.student_width, args.student_width))
    frozen_w /= max(np.linalg.norm(frozen_w, ord=2), 1e-12)
    source = rng.integers(0, args.vocab, size=args.positions)

    # Toy next-token targets derive from teacher geometry: a cyclic-successor
    # grammar whose output rows are a shifted copy of its input rows.
    sim = teacher_in[source] @ teacher_out.T
    target = np.argmax(sim, axis=1)

    def loss(xrows: np.ndarray, b: np.ndarray, a: np.ndarray) -> tuple[float, float]:
        x = xrows[source]
        h = x + .02 * np.tanh(x @ frozen_w)
        logits = 3.0 * (h @ a.T @ b.T)
        pred = np.argmax(logits, axis=1)
        return cross_entropy(logits, target), float(np.mean(pred == target))

    random_ce, random_top1 = loss(input_random, b_random, a_random)
    proj_ce, proj_top1 = loss(input_proj, b_proj, a_proj)
    result = {
        "label": "SYNTHETIC/TOY", "seed": args.seed,
        "vocab": args.vocab, "teacher_width": args.teacher_width,
        "student_width": args.student_width, "head_rank": args.rank,
        "positions": args.positions, "teacher_input_pca_variance_retained": retained,
        "frozen_trunk": "identity_plus_0.02_tanh_W", "head_logit_scale": 3.0,
        "arms": {
            "R0_random_separate_input_rank_r": {"initial_ce_nats": random_ce, "top1": random_top1},
            "P1_teacher_projection_separate_input_rank_r": {"initial_ce_nats": proj_ce, "top1": proj_top1},
        },
        "delta_projected_minus_random_ce_nats": proj_ce - random_ce,
        "limitations": ["toy labels derive from invented teacher geometry",
                        "initial CE is not trained LM BPB",
                        "no evidence for 16K Qwen quality or N64 timing"]
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
