"""Tokenizer-independent teacher-head orchestration.

The backend owns sequence state and logits. Its decode(seq, start, tokens, rows)
returns (position, head) pairs for exactly the requested positions. fork(src,
dst) copies the *entire current state*, including recurrent state, and clear(seq)
releases it. This interface intentionally does not assume a KV-only model.
"""
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, Any


class Backend(Protocol):
    def decode(self, seq: int, start: int, tokens: Sequence[int], rows: Sequence[int]) -> Sequence[tuple[int, Any]]: ...
    def fork(self, src: int, dst: int) -> None: ...
    def clear(self, seq: int) -> None: ...


@dataclass(frozen=True)
class Request:
    tokens: tuple[int, ...]
    rows: tuple[int, ...]


def score(backend: Backend, requests: Sequence[Request], reduce: Callable[[int, int, Any], None]) -> None:
    """Score requested rows, sharing common prefixes without rewinding state.

    Sequence IDs are internal; reduction must consume the head synchronously.
    Every request gets its own callback even when multiple requests share a row.
    Empty requests, duplicate rows, and invalid token/row IDs are rejected.
    """
    for r in requests:
        if not r.tokens or any(type(t) is not int or t < 0 for t in r.tokens):
            raise ValueError('tokens must be nonempty nonnegative integer IDs')
        if tuple(sorted(set(r.rows))) != r.rows or any(type(i) is not int or i < 0 or i >= len(r.tokens) for i in r.rows):
            raise ValueError('rows must be sorted unique valid positions')
    active = set()
    next_id = 0

    def walk(indices: list[int], pos: int, seq: int) -> None:
        nonlocal next_id
        groups = {}
        for i in indices:
            if pos < len(requests[i].tokens):
                groups.setdefault(requests[i].tokens[pos], []).append(i)
        # Fork all siblings before advancing any one of them: recurrent state
        # cannot in general be rolled back to an earlier token position.
        branches = []
        for j, (token, members) in enumerate(groups.items()):
            dst = seq
            if j:
                dst = next_id
                next_id += 1
                backend.fork(seq, dst)
                active.add(dst)
            branches.append((token, members, dst))
        for token, members, dst in branches:
            # Decode the maximal shared run in one call. A request ending here
            # is dropped from later groups but still receives its final heads.
            end = pos + 1
            while all(end < len(requests[i].tokens) for i in members):
                next_token = requests[members[0]].tokens[end]
                if any(requests[i].tokens[end] != next_token for i in members[1:]):
                    break
                end += 1
            requested = sorted({row for i in members for row in requests[i].rows if pos <= row < end})
            result = backend.decode(dst, pos, requests[members[0]].tokens[pos:end], requested)
            if [row for row, _ in result] != requested:
                raise RuntimeError('backend returned incorrect head rows')
            for row, head in result:
                for i in members:
                    if row in requests[i].rows:
                        reduce(i, row, head)
            walk(members, end, dst)
            if dst != seq:
                backend.clear(dst)
                active.remove(dst)

    if requests:
        active.add(0)
        next_id = 1
        try:
            walk(list(range(len(requests))), 0, 0)
        finally:
            for seq in sorted(active, reverse=True):
                backend.clear(seq)
