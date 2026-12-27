"""Reusable dependency compiler for writes into a shared linear buffer.

Addresses are in the caller's integral unit (bytes or sectors). An issued
write reserves its entire destination at publication. A reader's ACK is
the exclusive logical end of its *contiguous joined* data, never media
progress. A multi-reader object has one claim per reader. The compiler
does not assume that the immediately preceding writer covered all others.
"""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Claim:
    address: int
    size: int
    reader: int
    offset: int

    def __post_init__(self):
        if min(self.address, self.reader, self.offset) < 0 or self.size <= 0:
            raise ValueError("invalid cart claim")

    @property
    def end(self):
        return self.address + self.size


def clearance(address, end, claims):
    """Least contiguous ACK per earlier reader that covers this write."""
    if address < 0 or end <= address:
        raise ValueError("invalid write interval")
    required = {}
    for c in claims:
        right = min(end, c.end)
        if max(address, c.address) < right:
            ack = c.offset + right - c.address
            required[c.reader] = max(required.get(c.reader, 0), ack)
    return tuple(sorted(required.items()))


def compile_fences(groups, *, initial=(), regions=()):
    """For each publication derive the PI joins it must wait for.

    Each group contains the ranges written by that publication, labeled
    with all their future readers. Duplicate physical ranges with different
    readers represent shared data. Multiple producers in one publication
    may not partially overlap. Preexisting claims can live outside the
    writable pool. A future reader may never be clobbered to make room
    for its predecessor. This restriction applies to ordered consumers.
    """
    old = list(initial)
    fences = []
    for writes in groups:
        if not writes:
            raise ValueError("empty publication")
        required = {}
        intervals = sorted({(c.address, c.end) for c in writes})
        last = -1
        for start, end in intervals:
            if start < last:
                raise ValueError("overlap within one publication")
            if regions and not any(a <= start and end <= b for a, b in regions):
                raise ValueError("outside writable region")
            for reader, ack in clearance(start, end, old):
                required[reader] = max(required.get(reader, 0), ack)
            last = end
        if required and max(required) >= min(c.reader for c in writes):
            raise ValueError("ordered consumer would lose live data")
        fences.append(tuple(sorted(required.items())))
        old.extend(writes)
    return tuple(fences)


def cleared(fence, ack):
    """An ACK table is updated only at joins. Missing bytes keep it low."""
    for reader, end in fence:
        if ack[reader] < end:
            return False
    return True


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.19
