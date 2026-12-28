"""Derive FIFO buffering choices from resources and consumer boundaries.

A linked reader describes one placement. Use granted address ranges for plans
that can actually be placed. Without a map, return sizing hypotheses only.
A counterfactual never becomes a grant. No platform-specific constants here.
"""
from dataclasses import dataclass
from itertools import product

from .buffer_search import Lease


def disjoint(intervals):
    ordered = sorted(tuple(span) for span in intervals)
    end = 0
    for lo, hi in ordered:
        if any(type(t) is not int for t in (lo, hi)) or lo < end or lo >= hi:
            raise ValueError("invalid or overlapping memory ranges")
        end = hi
    return tuple(ordered)


def holes(grants, occupied):
    """Subtract every live range, including holes inside an occupied page."""
    reserved = disjoint(occupied)
    for left, right in disjoint(grants):
        for start, end in reserved:
            if end <= left:
                continue
            if start >= right:
                break
            if start > left:
                yield left, start
            left = max(left, end)
        if left < right:
            yield left, right


def slots(grants, occupied, size, alignment):
    if size <= 0 or alignment <= 0:
        raise ValueError("slot size and alignment must be positive")
    for lo, hi in holes(grants, occupied):
        start = -(-lo//alignment)*alignment
        stride = -(-size//alignment)*alignment
        for offset in range(start, hi-size+1, stride):
            yield offset


@dataclass(frozen=True)
class Budget:
    cart: tuple
    ram: tuple
    page_bytes: int
    landing_bytes: int
    source: str

    def __post_init__(self):
        for offsets, size in ((self.cart, self.page_bytes), (self.ram, self.landing_bytes)):
            if not offsets or size <= 0:
                raise ValueError("no usable transfer destination")
            disjoint((x, x+size) for x in offsets)

    @classmethod
    def size_only(cls, page_bytes, landing_bytes, stages):
        # With no allocator evidence, exercise concurrency up to the structural
        # pipeline depth and report the required additional bytes explicitly.
        if stages < 2:
            raise ValueError("need at least one producer and one consumer")
        return cls(tuple(i*page_bytes for i in range(stages)),
                   tuple(i*landing_bytes for i in range(stages-1)),
                   page_bytes, landing_bytes, "sizing only, no placement supplied")

    def dimensions(self, length):
        """Larger pools than the number of transfers cannot affect the result."""
        if length < 1:
            raise ValueError("empty dependency chain")
        return product(range(1, min(length, len(self.cart))+1),
                       range(1, min(length, len(self.ram))+1))


def intervals(rows, exhaustive=False):
    """Zero means join on demand. Positive periods are in complete legal steps."""
    maximum = max(rows)
    if maximum < 1:
        raise ValueError("consumer without a legal step")
    if exhaustive:
        return tuple(range(maximum))
    # Geometric spacing, including the last possible service point.
    return tuple(sorted({0, maximum-1} | {1 << i for i in range((maximum-1).bit_length())}))


def widen(budget, pages):
    """Pack equal banks from actually adjacent free pages, preserving holes."""
    if type(pages) is not int or pages < 1:
        raise ValueError("invalid width")
    if pages == 1:
        return budget
    width = pages*budget.page_bytes
    spans = []
    for begin in sorted(budget.cart):
        end = begin+budget.page_bytes
        if spans and spans[-1][1] == begin:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((begin, end))
    banks = tuple(slots(spans, (), width, budget.page_bytes))
    if not banks:
        raise ValueError("no contiguous bank of that width")
    return Budget(banks, budget.ram, width, budget.landing_bytes, budget.source)


def widths(budget):
    """All distinct integer page widths that physically fit, including one."""
    for pages in range(1, len(budget.cart)+1):
        try:
            yield pages, widen(budget, pages)
        except ValueError as error:
            if str(error) != "no contiguous bank of that width":
                raise
            return


def validate_leases(leases, budget):
    """Independent address sweep. Leases use order-stable half-open event IDs."""
    ends = {}
    peaks = {}
    for slot, lease in sorted(leases, key=lambda x: x[1].begin):
        if not isinstance(lease, Lease) or lease.pool not in ("cart", "ram") or lease.units != 1:
            raise ValueError("not a single transfer slot")
        pool = getattr(budget, lease.pool)
        if slot < 0 or slot >= len(pool) or not 0 <= lease.begin < lease.end:
            raise ValueError("unbacked lease")
        key = lease.pool, slot
        if lease.begin < ends.get(key, 0):
            raise ValueError("overwrote a live reader")
        ends[key] = lease.end
        peaks[lease.pool] = max(peaks.get(lease.pool, 0),
                                sum(p == lease.pool and e > lease.begin for (p, _), e in ends.items()))
    return peaks


def check_coverage(measured, required):
    """Never return a winner for an accidentally narrowed menu."""
    omitted = set(required).difference(measured)
    if omitted:
        raise ValueError(f"missing schedule comparisons: {sorted(omitted, key=str)[:5]!r}")


def frontier(rows, keys):
    """Keep non-dominated elapsed, occupancy, traffic and memory alternatives."""
    best = []
    for item in rows:
        scores = tuple(item[k] for k in keys)
        if any(all(x <= y for x, y in zip(old, scores)) for old, _ in best):
            continue
        best = [(old, value) for old, value in best
                if not all(x <= y for x, y in zip(scores, old))]
        best.append((scores, item))
    return [item for _, item in sorted(best, key=lambda p: p[0])]
