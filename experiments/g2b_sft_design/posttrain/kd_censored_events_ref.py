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


def _ids(values, size):
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in 'iu' or np.any(result >= size) or np.any(result < 0):
        raise ValueError('invalid IDs for declared domain')
    return result.astype(np.intp)


def lower_bound_kl(student_event_probs, teacher_id_to_event, top_ids, top_probs,
                   *, atol=1e-8):
    """Minimize KL(Q||P) over all completions of full-normalized cached mass.

    Each event gets its captured mass as a lower bound. Only events with an
    omitted teacher ID can receive any of the remaining mass. We deliberately
    do not use rank/order caps on individual omitted IDs, so the result is a
    lower bound even when the particular witness violates those caps.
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
    if total > 1 + atol:
        raise ValueError('cached teacher mass exceeds one')
    if total > 1 or len(ids) == len(mapping):
        if not math.isclose(total, 1, rel_tol=0, abs_tol=atol):
            raise ValueError('complete head does not sum to one')
        probs = probs / total
        total = 1.
    captured = np.bincount(mapping[ids], weights=probs, minlength=len(p))
    omitted = np.ones(len(mapping), dtype=bool)
    omitted[ids] = False
    free = np.bincount(mapping[omitted], minlength=len(p)) > 0
    tail = 1 - total
    q = captured.copy()
    if tail:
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
    return CensoredKL(max(value, 0.), q, captured, free, tail)
