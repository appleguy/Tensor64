"""Conservative probability accounting for aligned teacher boundary top-k soft labels.

Does not guess how unobserved tail mass is divided among projected/excluded rows.
Never performs ID-based KL. Distinct teacher/student vocabularies require a P1 map.
"""
from __future__ import annotations
import math
from collections import defaultdict

import numpy as np


def account_topk(projection, ids, log_probs, tail_mass: float, *, student_vocab: int, aligned: bool):
    """Return absolute FULL-softmax mass buckets, unnormalised projected student bins.

    Inputs: unique teacher IDs and their *full-distribution* natural-log probabilities;
    tail_mass is absolute mass of ALL omitted teacher IDs (not projected-only).
    Unknown tail allocation is NOT called excluded or projected. Map -1 is excluded.
    """
    if not aligned:
        raise ValueError("teacher/student token boundary not aligned; reject soft labels")
    proj = np.asarray(projection, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    lp = np.asarray(log_probs, dtype=np.float64)
    if ids.ndim != 1 or lp.ndim != 1 or ids.shape != lp.shape:
        raise ValueError("ids and log_probs must be same 1-D shape")
    if not (0 <= tail_mass <= 1 and math.isfinite(tail_mass)):
        raise ValueError("tail mass must be finite in [0,1]")
    if len(set(ids.tolist())) != len(ids) or np.any(ids < 0) or np.any(ids >= len(proj)):
        raise ValueError("invalid/duplicate teacher IDs")
    if not np.all(np.isfinite(lp)) or np.any(lp > 1e-10):
        raise ValueError("log probabilities must be finite and <= 0 (full-softmax)")
    if np.any(proj < -1) or np.any(proj >= student_vocab):
        raise ValueError("projection has invalid student IDs")
    p = np.exp(lp)
    if not math.isclose(float(p.sum()) + tail_mass, 1.0, abs_tol=2e-5):
        raise ValueError("top-k mass + residual must add to one; uncalibrated/top-k-normalised logs?")
    mapped = defaultdict(float)
    excluded = 0.0
    for tid, prob in zip(ids.tolist(), p.tolist()):
        sid = int(proj[tid])
        if sid < 0:
            excluded += prob
        else:
            mapped[sid] += prob
    projected = float(sum(mapped.values()))
    return dict(projected_mass=projected, excluded_mass=excluded, residual_tail_mass=float(tail_mass),
                total_mass=projected + excluded + float(tail_mass),
                projected_student_mass={str(i): v for i, v in sorted(mapped.items())},
                projected_mass_possible_range=[projected, projected + float(tail_mass)],
                excluded_mass_possible_range=[excluded, excluded + float(tail_mass)],
                interpretation="full-vocab teacher probability, projected observed top-k only; residual UNKNOWN",
                comparable_kl=False)


def exact_iid_teacher_string_next(decompositions, probs, prefix, alphabet=(0, 1, 2)):
    """Exact student-symbol conditional across ALL tokenizations of a string prefix.

    Toy-only assumption: teacher tokens are IID, each teacher step has the same
    categorical distribution. This lets us integrate teacher-token sequences,
    including prefix paths that end at a teacher boundary and sample ANOTHER
    teacher token. This differs from marginal_next, which treats END as unknown.
    The recursion terminates because teacher token strings are nonempty.
    """
    from functools import lru_cache

    if len(decompositions) != len(probs):
        raise ValueError("decomposition/probability lengths differ")
    if any(not pieces for pieces in decompositions.values()):
        raise ValueError("empty teacher token would make recursion nonterminating")
    if not math.isclose(sum(float(probs[tid]) for tid in decompositions), 1.0, abs_tol=1e-12):
        raise ValueError("IID teacher probabilities must sum to one")
    prefix = tuple(prefix)
    alphabet = tuple(alphabet)

    @lru_cache(None)
    def prefix_probability(rest):
        if not rest:
            return 1.0
        total = 0.0
        for tid, pieces in decompositions.items():
            pieces = tuple(pieces)
            p = float(probs[tid])
            if len(pieces) <= len(rest) and rest[:len(pieces)] == pieces:
                total += p * prefix_probability(rest[len(pieces):])
            elif len(pieces) > len(rest) and pieces[:len(rest)] == rest:
                total += p  # one token already covers the entire required prefix
        return total

    parent = prefix_probability(prefix)
    if not parent:
        raise ValueError("prefix has zero probability under toy teacher")
    nxt = {symbol: prefix_probability(prefix + (symbol,)) / parent for symbol in alphabet}
    if not math.isclose(sum(nxt.values()), 1.0, abs_tol=1e-12):
        raise ValueError("alphabet does not cover teacher strings")
    return dict(prefix_probability=parent, next=nxt)


def toy_comparison(token_ids: list[int]):
    """Six actual teacher vocab IDs over a synthetic a/b/c student alphabet.

    At an initial teacher boundary, P1 equals the exact first-character
    marginal. The IID-teacher string DP then computes exact multi-token
    string-prefix conditionals, including END paths continuing to another
    teacher step. This assumption is synthetic, not true language-model logits.
    """
    if len(token_ids) != 6 or len(set(token_ids)) != 6:
        raise ValueError("need six distinct teacher IDs")
    from marginalization_fixture import build_prefix_index, marginal_next, _normalise
    decomp = [(0,), (0, 1), (0, 1, 2), (1,), (1, 2), (2,)]
    probs = [0.10, 0.20, 0.30, 0.05, 0.15, 0.20]
    d = dict(zip(token_ids, decomp))
    p = np.zeros(max(token_ids) + 1, dtype=np.float64)
    p[token_ids] = probs
    index = build_prefix_index(d)
    full, end, tot = marginal_next(p, d, index, ())
    assert end == 0 and math.isclose(tot, 1.0)
    p1 = defaultdict(float)
    for tid, pieces in d.items():
        p1[pieces[0]] += p[tid]
    exact = _normalise(full)
    tv = lambda a, b: 0.5 * sum(abs(a.get(j, 0.) - b.get(j, 0.)) for j in set(a) | set(b))
    top3ids = [token_ids[i] for i in (1, 2, 5)]
    top_mask = np.zeros(len(p), dtype=np.bool_)
    top_mask[top3ids] = True
    trunc, _, _ = marginal_next(p, d, index, (), keep=top_mask)
    inside, end_inside, tot_inside = marginal_next(p, d, index, (0,))
    iid_probs = {tid: float(p[tid]) for tid in d}
    full_boundary = exact_iid_teacher_string_next(d, iid_probs, ())
    full_a = exact_iid_teacher_string_next(d, iid_probs, (0,))
    full_ab = exact_iid_teacher_string_next(d, iid_probs, (0, 1))
    return dict(teacher_ids=token_ids, toy_teacher_probs=probs,
                p1_boundary=dict(p1), exact_boundary=exact,
                p1_vs_exact_boundary_tv=tv(p1, exact),
                top3_vs_exact_boundary_tv=tv(_normalise(trunc), exact),
                inside_a_exact_continuation=_normalise(inside),
                reused_boundary_p1_vs_inside_a_tv=tv(_normalise(p1), _normalise(inside)),
                inside_a_END_mass=end_inside / tot_inside,
                full_sequence_boundary_exact=full_boundary["next"],
                full_sequence_after_a_exact=full_a["next"],
                full_sequence_after_ab_exact=full_ab["next"],
                full_sequence_prefix_mass_a=full_a["prefix_probability"],
                full_sequence_prefix_mass_ab=full_ab["prefix_probability"],
                p1_vs_exact_full_sequence_boundary_tv=tv(p1, full_boundary["next"]),
                reused_boundary_p1_vs_exact_full_sequence_after_a_tv=tv(p1, full_a["next"]),
                continuation_only_vs_exact_full_sequence_after_a_tv=tv(_normalise(inside), full_a["next"]),
                qualification="exact over all IID teacher-token sequences for string prefixes; synthetic stationary teacher only; NOT model logits")
