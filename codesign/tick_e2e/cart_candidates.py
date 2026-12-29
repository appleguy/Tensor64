"""Enumerate guarded cart placements and rank them by pending bank exposure."""
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Sequence

from codesign.tick_e2e.cart_pending import PendingScore, score_pending


Interval = tuple[int, int]


@dataclass(frozen=True)
class PageShape:
    payload_bytes: int
    alignment: int
    guard_before: int = 0
    guard_after: int = 0

    def __post_init__(self):
        values = (self.payload_bytes, self.alignment, self.guard_before, self.guard_after)
        if (any(type(value) is not int for value in values) or self.payload_bytes <= 0
                or self.alignment <= 0 or min(self.guard_before, self.guard_after) < 0):
            raise ValueError("invalid page geometry")

    def guarded(self, start: int) -> Interval:
        return start - self.guard_before, start + self.payload_bytes + self.guard_after


@dataclass(frozen=True)
class RankedLayout:
    pages: tuple[int, ...]
    score: PendingScore


@dataclass(frozen=True)
class LayoutSearch:
    layouts: tuple[RankedLayout, ...]
    examined_nodes: int
    complete: bool


def _overlap(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _ordered(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((lo, hi) for lo, hi in intervals)
    if any(type(lo) is not int or type(hi) is not int or not 0 <= lo < hi for lo, hi in ordered):
        raise ValueError("expected nonnegative half-open intervals")
    return ordered


def _available(free: Iterable[Interval], excluded: Iterable[Interval]) -> list[Interval]:
    spans = _ordered(free)
    if any(_overlap(a, b) for a, b in zip(spans, spans[1:])):
        raise ValueError("free intervals must be disjoint")
    for block in _ordered(excluded):
        pieces = []
        for lo, hi in spans:
            if not _overlap((lo, hi), block):
                pieces.append((lo, hi))
                continue
            if lo < block[0]:
                pieces.append((lo, block[0]))
            if block[1] < hi:
                pieces.append((block[1], hi))
        spans = pieces
    return spans


def rank_layouts(
    groups: Iterable[Mapping],
    *,
    free: Iterable[Interval],
    excluded: Iterable[Interval],
    shapes: Sequence[PageShape],
    bank_for: Callable[[int], Hashable],
    original: Sequence[int] | None = None,
    max_nodes: int = 20_000,
    bank_bytes: int | None = None,
) -> LayoutSearch:
    """Offer guarded layouts in order of secondary score and then address tuple.

    Free intervals grant every byte they contain, including guards. Exclusions
    remove bytes from those grants. Consecutive shapes specify logical page IDs.
    Each attempted aligned placement costs a search node, including candidates
    rejected for overlap. A capped search ranks only its explored layouts, and
    includes the legal original if supplied. Controller eligibility and modeled
    makespan are separate caller constraints.

    With bank_bytes, enumerate bank sequences, not all byte permutations.
    Equal guarded shapes in a bank are interchangeable for this score.
    Greedy earliest finish gives maximum capacity in each disjoint bank.
    The caller's bank_for must be constant inside each such bank.
    """
    groups = tuple(groups)
    shapes = tuple(shapes)
    original = None if original is None else tuple(original)
    if not shapes or (original is not None and len(shapes) != len(original)):
        raise ValueError("logical page shapes and original layout must have the same positive length")
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("positive search node limit required")
    available = _available(free, excluded)
    if bank_bytes is not None:
        if type(bank_bytes) is not int or bank_bytes < 1 or len(set(shapes)) != 1:
            raise ValueError("bank reduction needs a positive width and equal shapes")
        if any(lo // bank_bytes != (hi-1) // bank_bytes for lo,hi in available):
            raise ValueError("split grants at bank boundaries before reducing layouts")

    initial = []
    for page, shape in zip(original or (), shapes):
        if type(page) is not int or page < 0 or page % shape.alignment:
            raise ValueError("original page start violates alignment")
        span = shape.guarded(page)
        if not any(lo <= span[0] and span[1] <= hi for lo, hi in available):
            raise ValueError("original page extent is outside available space")
        if any(_overlap(span, other) for other in initial):
            raise ValueError("original guarded page extents overlap")
        initial.append(span)

    for group in groups:
        for ordinal, request in enumerate(group["requests"]):
            if request["pi_bytes"] > shapes[ordinal % len(shapes)].payload_bytes:
                raise ValueError("request exceeds its logical page payload")

    scores = {}
    layouts = {}
    nodes = 0

    def publish(pages):
        if pages in layouts:
            return
        pattern = tuple(map(bank_for, pages))
        if pattern not in scores:
            scores[pattern] = score_pending(groups, pages, bank_for)
        layouts[pages] = RankedLayout(pages, scores[pattern])

    def visit(pages, occupied):
        nonlocal nodes
        if len(pages) == len(shapes):
            publish(pages)
            return True
        shape = shapes[len(pages)]
        offered = set()
        for lo, hi in available:
            if bank_bytes and lo // bank_bytes in offered:
                continue
            low = lo + shape.guard_before
            start = ((low + shape.alignment - 1) // shape.alignment) * shape.alignment
            stop = hi - shape.payload_bytes - shape.guard_after + 1
            for address in range(start, stop, shape.alignment):
                if nodes == max_nodes:
                    return False
                nodes += 1
                span = shape.guarded(address)
                if any(_overlap(span, other) for other in occupied):
                    continue
                if not visit((*pages, address), (*occupied, span)):
                    return False
                if bank_bytes:
                    offered.add(lo // bank_bytes)
                    break
        return True

    if original is not None:
        publish(original)
    complete = visit((), ())
    ranked = tuple(sorted(layouts.values(), key=lambda row: (row.score.tie_break, row.pages)))
    return LayoutSearch(ranked, nodes, complete)
