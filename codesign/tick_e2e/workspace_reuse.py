"""Check an ordered scratch reuse against existing Tick leases and DMA rules.

The order is an admitted event sequence, not estimated times. Each lease
includes both endpoints, so reuse at the releasing event is invalid.
"""
from collections import defaultdict
from dataclasses import dataclass

from . import joint_cache as cache
from .joint_residency import Grant


@dataclass(frozen=True)
class Hold:
    owner: str
    span: tuple[int, int]
    first: str
    last: str


@dataclass(frozen=True)
class Transfer:
    part: str
    issue: str
    joined: str
    writes_ram: bool


def place(home, grant, layout, *, alignment, exclusions=()):
    """Subdivide a caller-granted union. Never grant spare bytes by inference."""
    if not grant or tuple(grant) != tuple(home) or not layout:
        raise ValueError("missing or moved workspace grant")
    lo, end = home
    allowed = Grant((tuple(grant),), align=alignment, guard_before=0, guard_after=0)
    if not allowed.permits(lo, end-lo):
        raise ValueError("unaligned workspace")
    cache.Lease("workspace", lo, end)
    if any(lo < b and a < end for a, b in exclusions):
        raise ValueError("workspace overlaps a protected range")
    cursor = lo
    parts = {}
    for name, (size, align) in layout.items():
        if (not name or type(size) is not int or size <= 0 or type(align) is not int
                or align <= 0 or align & (align-1)):
            raise ValueError("invalid workspace member")
        align = max(align, cache.LINE)
        start = (cursor + align-1) // align * align
        parts[name] = (start, start+size)
        cursor = cache.bounds(start, size)[1]
        if cursor > end:
            raise ValueError("workspace exceeds linked grant")
    return parts


def check_window(order, workspace, parts, holds, transfers):
    """Verify alias order and conservative cache operations at selected joins."""
    pos = {event: i for i, event in enumerate(order)}
    if len(pos) != len(order):
        raise ValueError("duplicate workspace event")

    def index(event):
        if event not in pos:
            raise ValueError(f"missing workspace event {event}")
        return pos[event]

    acquire, release, issue, join = (defaultdict(list) for _ in range(4))
    for h in (*holds, workspace):
        if index(h.first) > index(h.last):
            raise ValueError("reversed workspace lifetime")
        acquire[h.first].append(cache.Lease(h.owner, *h.span))
        release[h.last].append(h.owner)
    for ticket, t in enumerate(transfers, 1):
        if not index(workspace.first) <= index(t.issue) < index(t.joined) < index(workspace.last):
            raise ValueError("DMA outside workspace lifetime")
        lo, hi = parts[t.part]
        issue[t.issue].append(cache.Dma(ticket, workspace.owner, lo, hi-lo, t.writes_ram))
        join[t.joined].append(ticket)

    replay = cache.Replay()
    for event in order:
        for lease in acquire[event]:
            replay.acquire(lease)
        for dma in issue[event]:
            replay.begin(dma)
        for ticket in join[event]:
            replay.join(ticket)
        for owner in release[event]:
            replay.release(owner)
    return replay.finish().boundaries
