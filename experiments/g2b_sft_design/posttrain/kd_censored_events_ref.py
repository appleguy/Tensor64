"""CPU reference for a top-K projected event KL with an unidentified teacher tail.

Inputs must be a same-context, externally justified common-event partition. A
complete teacher-head ID→event table is required (REST is an ordinary event).
A one-piece heuristic alone does not establish a common byte event. This
reference does not infer alignments, classify specials, or alter training.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CensoredKL:
    value: float
    teacher_witness: np.ndarray
    captured: np.ndarray
    tail_can_enter: np.ndarray
    tail: float
    event_upper: np.ndarray | None = None


def _ids(values, size):
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in 'iu' or np.any(result >= size) or np.any(result < 0):
        raise ValueError('invalid IDs for declared domain')
    return result.astype(np.intp)


def _bounded_waterfill(p, lower, upper):
    # The one dual scale satisfies sum(clip(scale * P, lower, upper))=1.
    # Work in log-space so tiny positive student probabilities are safe.
    logp = np.log(p)
    lo, hi = -48., -float(logp.min()) + 1.
    for _ in range(90):
        mid = (lo + hi) / 2
        q = np.clip(np.exp(np.minimum(logp + mid, 0.)), lower, upper)
        if math.fsum(q) < 1.:
            lo = mid
        else:
            hi = mid
    return np.clip(np.exp(np.minimum(logp + hi, 0.)), lower, upper)


def lower_bound_kl(student_event_probs, teacher_id_to_event, top_ids, top_probs,
                   *, atol=1e-8, exact_topk_ranks=False):
    """Minimize KL(Q||P) over all completions of full-normalized cached mass.

    Each event gets its captured mass as a lower bound. Only events with an
    omitted teacher ID can receive any of the remaining mass. By default
    rank caps are unknown: the witness need not be realizable at ID level.

    exact_topk_ranks requires an unfiltered, exact full-normalized true top-K
    row. Then each omitted ID is at most the smallest listed probability.
    The resulting event caps are sufficient as well as necessary because
    the partition assigns each head ID to exactly one event. Return the
    sharp minimum, not the true KL unless the event masses are identified.
    Do not use this flag for rounded or approximate cache rows.
    """
    p = np.asarray(student_event_probs, dtype=np.float64)
    if (p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p <= 0)
            or not math.isclose(math.fsum(p), 1, rel_tol=0, abs_tol=atol)):
        raise ValueError('student event probabilities must be positive and normalized')
    p = p / math.fsum(p)
    mapping = _ids(teacher_id_to_event, len(p))
    ids = _ids(top_ids, len(mapping))
    probs = np.asarray(top_probs, dtype=np.float64)
    if (not len(ids) or len(np.unique(ids)) != len(ids) or probs.shape != ids.shape
            or not np.isfinite(probs).all() or np.any(probs < 0)):
        raise ValueError('invalid cached probability row')
    total = math.fsum(probs)
    # The certified path permits float64 arithmetic error, not tolerance
    # for serialized cache rounding or a missing full-head residual.
    roundoff = 8 * np.finfo(np.float64).eps
    mass_atol = roundoff if exact_topk_ranks else atol
    if total > 1 + mass_atol:
        raise ValueError('cached teacher mass exceeds one')
    if total > 1 or len(ids) == len(mapping):
        if not math.isclose(total, 1, rel_tol=0, abs_tol=mass_atol):
            raise ValueError('complete head does not sum to one')
        probs = probs / total
        total = 1.
    captured = np.bincount(mapping[ids], weights=probs, minlength=len(p))
    omitted = np.ones(len(mapping), dtype=bool)
    omitted[ids] = False
    omitted_counts = np.bincount(mapping[omitted], minlength=len(p))
    free = omitted_counts > 0
    tail = 1 - total
    upper = None
    q = captured.copy()
    if exact_topk_ranks:
        capacity = omitted_counts * probs.min()
        # A true top-K row can hide no more than this total mass. Only
        # absorb floating arithmetic error, not cache rounding tolerances.
        if tail > math.fsum(capacity) + roundoff:
            raise ValueError('cached teacher tail cannot fit exact top-K rank caps')
        upper = captured + np.minimum(capacity, tail)
        if tail:
            q = _bounded_waterfill(p, captured, upper)
    elif tail:
        # KKT: Q_i=max(captured_i, scale*P_i) on the tail-reachable
        # events. Release events by increasing captured/P threshold.
        order = np.flatnonzero(free)
        order = order[np.argsort(captured[order] / p[order], kind='stable')]
        mass, student_mass = tail, 0.
        for n, idx in enumerate(order):
            mass += captured[idx]
            student_mass += p[idx]
            scale = mass / student_mass
            if n + 1 == len(order) or scale <= captured[order[n + 1]] / p[order[n + 1]]:
                active = order[:n + 1]
                q[active] = scale * p[active]
                break
    nonzero = q > 0
    value = math.fsum(q[nonzero] * (np.log(q[nonzero]) - np.log(p[nonzero])))
    return CensoredKL(max(value, 0.), q, captured, free, tail, upper)
