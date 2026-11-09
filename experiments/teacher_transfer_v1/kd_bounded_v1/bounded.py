"""Budgeted teacher-head traversal for longest-student-byte-prefix KD.

The head budget includes the root. Teacher-special paths are excluded and the remaining completed and frontier
path mass is normalized globally; excluded mass is returned, not silently mapped.
A healed prefix is conditioned on only after all path masses are accumulated.
Heads are probabilities over the entire native output width, not top-k logits.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


class Trie:
    def __init__(self, pieces: Sequence[bytes | None]):
        self.next: list[dict[int, int]] = [{}]
        self.ids: list[int | None] = [None]
        for token, piece in enumerate(pieces):
            if piece is None:
                continue
            if not piece:
                raise ValueError('empty student piece')
            state = 0
            for byte in piece:
                if byte not in self.next[state]:
                    self.next[state][byte] = len(self.next)
                    self.next.append({})
                    self.ids.append(None)
                state = self.next[state][byte]
            if self.ids[state] is not None:
                raise ValueError('duplicate student byte piece')
            self.ids[state] = token

    def longest(self, data: bytes) -> tuple[int | None, bool]:
        state = 0
        last = None
        for byte in data:
            child = self.next[state].get(byte)
            if child is None:
                return last, True
            state = child
            if self.ids[state] is not None:
                last = self.ids[state]
            if not self.next[state]:
                return last, True
        return last, not self.next[state]


@dataclass(frozen=True)
class State:
    heal: int = 0
    trie: int = 0
    last: int | None = None


def advance(trie: Trie, heal: bytes, state: State, piece: bytes):
    """Return (match, next state, token): match false is a healing mismatch."""
    h, node, last = state.heal, state.trie, state.last
    for c in piece:
        if h < len(heal):
            if c != heal[h]:
                return False, None, None
            h += 1
            continue
        child = trie.next[node].get(c)
        if child is None:
            # No matching single byte is an unresolved output category.
            return True, None, last
        node = child
        if trie.ids[node] is not None:
            last = trie.ids[node]
        if not trie.next[node]:
            return True, None, last
    return True, State(h, node, last), None


def traverse(student: Trie, teacher_pieces: Sequence[bytes | None],
             head: Callable[[tuple[int, ...]], Sequence[float]], budget: int,
             heal: bytes = b'', *, numpy_check: bool = False):
    """Return conservative longest-match conditional probability intervals.

    Prefixes in ``queried`` are relative to the canonical healed teacher
    history, allowing a writer to evaluate and cache those exact native paths.
    Unknown non-byte teacher rows are controls. Frontier is never discarded.
    """
    if budget < 1:
        raise ValueError('budget includes root and must be positive')
    width = len(teacher_pieces)
    if any(p == b'' for p in teacher_pieces):
        raise ValueError('empty ordinary teacher piece')
    heap = [(-1., (), State())]
    lower: dict[int, float] = {}
    unresolved = rejected = excluded = 0.
    special = []
    queried = []
    while heap and len(queried) < budget:
        negmass, path, state = heapq.heappop(heap)
        mass = -negmass
        q = np.asarray(head(path), dtype=np.float64)
        if q.shape != (width,) or not np.isfinite(q).all() or np.any(q < 0):
            raise ValueError('head must be full-width finite probabilities')
        total = float(q.sum())
        if not 0.9998 <= total <= 1.0002:
            raise ValueError('head not normalized')
        q = q / total
        ordinary = np.fromiter((p is not None for p in teacher_pieces), bool, count=width)
        removed = float(q[~ordinary].sum())
        special.append(removed)
        queried.append(path)
        excluded += mass * removed
        if numpy_check and abs(float(q.sum()) - 1) > 1e-10:
            raise AssertionError('independent numpy normalization check')
        for tid in np.flatnonzero(ordinary & (q > 0)):
            part = mass * float(q[tid])
            matched, nxt, result = advance(student, heal, state, teacher_pieces[tid])
            if not matched:
                rejected += part
            elif nxt is None:
                if result is None:
                    unresolved += part
                else:
                    lower[result] = lower.get(result, 0.) + part
            else:
                heapq.heappush(heap, (-part, path + (int(tid),), nxt))
    unresolved += math.fsum(-x[0] for x in heap)
    # The unresolved paths include both healed and not-yet-healed mass.
    # Treating all as healed gives safe conservative conditional intervals.
    resolved = math.fsum(lower.values())
    denom = resolved + unresolved
    if denom <= 0:
        return dict(queried=queried, lower={}, upper={}, unresolved=1.,
                    rejected=rejected, excluded=excluded, special_mass=special, healed_mass_interval=[0., 0.])
    lo = {i: p / denom for i, p in lower.items()}
    hi = {i: min(1., (p + unresolved) / denom) for i, p in lower.items()}
    return dict(queried=queried, lower=lo, upper=hi,
                unresolved=unresolved / denom, rejected=rejected, excluded=excluded,
                special_mass=special, healed_mass_interval=[resolved, denom])


def reduce_top32(result, *, check=False):
    """Lower-bound top-32, lower tail, and unresolved interval [0,u].

    Ranking is by lower mass (not a claim about exact top-32 under uncertainty).
    A token absent from the lower map can have upper bound u.
    """
    lower = result['lower']
    rows = sorted(lower.items(), key=lambda x: (-x[1], x[0]))[:32]
    chosen = {i for i, _ in rows}
    tail = math.fsum(p for i, p in lower.items() if i not in chosen)
    u = result['unresolved']
    if check:
        v = np.asarray(list(lower.values()), dtype=np.float64)
        assert abs(float(v.sum()) + u - 1.) < 1e-9
        assert abs(sum(p for _, p in rows) + tail + u - 1.) < 1e-9
    return dict(top32=[dict(id=i, lower=p, upper=min(1., p + u)) for i, p in rows],
                tail_lower=tail, tail_upper=min(1., tail + u),
                unresolved_interval=[0., u])
