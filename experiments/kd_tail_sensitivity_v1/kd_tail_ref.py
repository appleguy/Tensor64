"""T-73: independent float64 numpy reference for the pinned top-32 + tail-bucket KD objective.

Pinned target (must stay unchanged): experiments/t64_quality/kd_loss_v1.py::kd_term

    L(lg) = -sum_{i in C} q_i log p_i - t * log(1 - sum_{i in C} p_i)

where p = softmax(lg) over the full student vocabulary V, C is the cached id set (K=32),
q_i are the cached teacher probabilities (sum 1 - t) and t is the teacher tail mass.

This module recomputes L and dL/dlg in pure float64 numpy with deliberately different
algorithms (explicit stable softmax + log(tau) instead of torch complement logsumexp)
so agreement with the pinned torch implementation is evidence, not shared code.

Analytic gradient (derived here, verified against central finite differences in the tests):
    tau = 1 - sum_{i in C} p_i   (student complement mass)
    k in C:     dL/dlg_k = p_k - q_k
    k not in C: dL/dlg_k = p_k * (1 - t/tau)
Both branches are finite for tau > 0; at t = 0 the objective reduces exactly to CE
against q embedded in the full vocabulary (gradient p - q_embedded).
"""
from __future__ import annotations

import numpy as np


def softmax64(lg: np.ndarray) -> np.ndarray:
    m = lg.max(axis=-1, keepdims=True)
    e = np.exp(lg - m)
    return e / e.sum(axis=-1, keepdims=True)


def cached_split64(p: np.ndarray, topi: np.ndarray):
    """Return (p_cached [.., K], tau [..]) with tau = 1 - sum of cached student mass."""
    topi = np.asarray(topi)
    if topi.ndim == 1 and p.ndim > 1:
        topi = topi.reshape((1,) * (p.ndim - 1) + topi.shape)
    pc = np.take_along_axis(p, topi, axis=-1)
    tau = 1.0 - pc.sum(axis=-1)
    return pc, tau


def bucket_loss64(lg: np.ndarray, q: np.ndarray, t: float, topi: np.ndarray) -> np.ndarray:
    """Loss per row. +inf when the teacher tail mass t > 0 lands on zero student complement."""
    p = softmax64(lg)
    pc, tau = cached_split64(p, topi)
    first = -(q * np.log(pc)).sum(axis=-1)
    log_tau = np.where(tau > 0.0, np.log(np.where(tau > 0.0, tau, 1.0)), -np.inf)
    second = np.where(t > 0.0, t * (-log_tau), 0.0)  # -t*log(tau); +inf if tau <= 0
    return first + second


def bucket_grad64(lg: np.ndarray, q: np.ndarray, t: float, topi: np.ndarray) -> np.ndarray:
    """Analytic gradient per row, shape [.., V]. Requires tau > 0 for exactness at non-cached ids."""
    p = softmax64(lg)
    _, tau = cached_split64(p, topi)
    g = p.copy()
    g[..., topi] = p[..., topi] - q
    scale = 1.0 - t / np.where(tau > 0.0, tau, 1.0)
    mask = np.ones(p.shape, dtype=bool)
    mask[..., topi] = False
    g = np.where(mask, p * scale[..., None], g)
    return g


def finite_diff_grad64(lg: np.ndarray, q: np.ndarray, t: float, topi: np.ndarray,
                       h: float = 1e-6, chunk: int = 512) -> np.ndarray:
    """Central finite-difference gradient of bucket_loss64 (independent cross-check).

    Coordinates are perturbed in vectorized chunks over the last (vocabulary) axis.
    """
    lg = np.asarray(lg, dtype=np.float64)
    vdim = lg.shape[-1]
    g = np.zeros_like(lg)
    for start in range(0, vdim, chunk):
        sel = np.arange(start, min(start + chunk, vdim))
        pos = np.arange(sel.size)
        step = np.zeros((sel.size, vdim))
        step[pos, sel] = h * np.maximum(1.0, np.abs(lg[sel]))
        lp = bucket_loss64(lg[None, :] + step, q, t, topi)
        lm = bucket_loss64(lg[None, :] - step, q, t, topi)
        g[sel] = (lp - lm) / (2.0 * step[pos, sel])
    return g


def ce_full64(p: np.ndarray, teacher: np.ndarray) -> float:
    """True cross-entropy -sum_v teacher_v log p_v against a full-vocabulary teacher distribution."""
    return float(-(teacher * np.log(p)).sum())


def ce_grad64(p: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    """Gradient of ce_full64 w.r.t. student logits: p - teacher."""
    return p - teacher


def make_teacher_completion(q: np.ndarray, t: float, topi: np.ndarray, vocab: int,
                            tail_alloc: str, focus_ids=(100, 200)) -> np.ndarray:
    """Synthetic full-vocabulary teacher distribution consistent with (q, t, topi).

    tail_alloc: 'uniform' | 'concentrated' | 'split' over the non-cached ids.
    ANALYTIC device only: no such full distribution exists in the cache.
    """
    teacher = np.zeros(vocab, dtype=np.float64)
    teacher[topi] = q
    non = np.setdiff1d(np.arange(vocab), np.asarray(topi))
    if t <= 0.0:
        return teacher
    if tail_alloc == "uniform":
        teacher[non] = t / len(non)
    elif tail_alloc == "concentrated":
        teacher[focus_ids[0]] = t
    elif tail_alloc == "split":
        teacher[focus_ids[0]] = 0.5 * t
        teacher[focus_ids[1]] = 0.5 * t
    else:
        raise ValueError(tail_alloc)
    return teacher
