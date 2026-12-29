"""Compare observed media and DMA operations with a bound execution plan.

Trace order establishes which staged data the DMA could read. Membership is
checked per phase, including multiplicity, with no assumption about route order.
PI lifetime replay uses independent DMA finish and CPU idle observations.
SD ready and final consumer release require their own observations.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Transfer:
    phase: int
    lba: int
    cart: int
    ram: int
    size: int
    stage: bool


def replay(expected, observations, bounds, sector_size, *, rail_clocks=False):
    """Observations are (rail, clock, source, destination, size) in bus coordinates."""
    if (sector_size <= 0 or len(bounds) < 2 or
            any(a >= b for a, b in zip(bounds, bounds[1:]))):
        raise ValueError("invalid sector size or clock boundaries")
    need = Counter()
    for move in expected:
        if (move.phase not in range(len(bounds)-1) or move.lba < 0 or
                move.size <= 0 or move.size % sector_size):
            raise ValueError(f"unbound transfer {move}")
        if move.stage:
            need[move.phase, 'sd', move.lba, move.cart, move.size, None] += 1
        need[move.phase, 'pi', move.cart, move.ram, move.size, move.lba] += 1

    # Map every staged sector to its latest write, including partial overlaps
    # and aliases from a different starting address. No initial residency.
    current = {}
    totals = [Counter() for _ in bounds[:-1]]
    last = {}
    previous_phase = 0
    for i, (rail, clock, src, dst, size) in enumerate(observations, 1):
        phase = bisect_right(bounds, clock) - 1
        domain = rail if rail_clocks else None
        if clock < last.get(domain, bounds[0]) or not previous_phase <= phase < len(totals):
            raise ValueError(f"trace row {i} outside ordered measurement windows")
        last[domain] = clock
        previous_phase = phase
        if rail not in ('sd', 'pi') or size <= 0 or size % sector_size:
            raise ValueError(f"trace row {i} has invalid type or size")
        cart = dst if rail == 'sd' else src
        if cart % sector_size:
            raise ValueError(f"trace row {i} has unaligned cartridge address")
        sectors = range(cart // sector_size, (cart + size) // sector_size)
        lba = None
        if rail == 'sd':
            for offset, index in enumerate(sectors):
                current[index] = src + offset
        else:
            lba = current.get(sectors.start)
            if lba is None or any(current.get(k) != lba+j for j,k in enumerate(sectors)):
                raise ValueError(f"trace row {i} missing or overwritten SD source")
        key = (phase, rail, src, dst, size, lba)
        if need[key] < 1:
            raise ValueError(f"trace row {i} is outside the plan: {key}")
        need[key] -= 1
        totals[phase][rail+'_calls'] += 1
        totals[phase][rail+'_bytes'] += size
    if any(need.values()):
        raise ValueError(f"missing planned transfer: {next(k for k in need if need[k])}")
    return [dict(row) for row in totals]


def _union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            raise ValueError('empty or reversed event')
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], b)
        else:
            merged.append((a, b))
    return merged


def overlap(left, right):
    """Measure intersection of two unions of half-open intervals."""
    spans = _union(right)
    j = total = 0
    for a, b in _union(left):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        while j < len(spans) and spans[j][0] < b:
            x, y = spans[j]
            total += min(b, y) - max(a, x)
            if y > b:
                break
            j += 1
    return total


def dma_overlap_bounds(packets, busy, *, unit_bytes, ticks_per_unit):
    """Bound DMA overlap from disjoint (first, end, bytes) envelopes.

    The measured busy intervals and the transfer floor must share a clock.
    Count slack independently in each envelope, without assuming DMA fills it.
    """
    if (type(unit_bytes) is not int or unit_bytes <= 0 or
            type(ticks_per_unit) is not int or ticks_per_unit <= 0):
        raise ValueError("invalid transfer geometry")
    spans = _union(busy)
    ends = [b for a, b in spans]
    starts = [a for a, b in spans]
    previous = low = high = 0
    for a, b, size in sorted(packets):
        if (any(type(v) is not int for v in (a, b, size)) or a < previous
                or size <= 0 or size % unit_bytes):
            raise ValueError("invalid or overlapping DMA envelopes")
        minimum = size // unit_bytes * ticks_per_unit
        if b - a < minimum:
            raise ValueError("DMA envelope below transfer floor")
        previous = b
        inside = overlap([(a, b)], spans[bisect_right(ends, a):bisect_right(starts, b)])
        low += max(0, minimum - (b - a - inside))
        high += inside
    return low, high


def pi_windows(observations, completions, bounds):
    """Check a single PI engine after replay, using one ordered clock domain.

    Completions are (event, clock, RAM address, bytes) for each finish and
    subsequent CPU observation of idle. An SD start reserves its entire
    destination. Keep each PI source unchanged until idle is observed.
    """
    if len(bounds) < 2 or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("invalid PI clock boundaries")
    results = [Counter() for _ in bounds[:-1]]
    events = iter(completions)
    previous = joined = bounds[0]
    for rail, start, src, dst, size in observations:
        phase = bisect_right(bounds, start) - 1
        if not previous <= start < bounds[-1] or size <= 0:
            raise ValueError("invalid issue order or size")
        previous = start
        counts = results[phase]
        if rail == 'sd':
            if start < joined:
                if dst < source_end and source < dst + size:
                    raise ValueError("SD overwrites a live PI source")
                counts['sd_starts_during_dma' if start < finished else 'sd_starts_before_idle'] += 1
            continue
        if rail != 'pi' or start < joined:
            raise ValueError("expected a PI issue after idle")
        source, source_end = src, src + size
        times = []
        for expected in ('finish', 'idle'):
            row = next(events, None)
            if row is None:
                raise ValueError(f"missing PI {expected}")
            kind, tick, ram, length = row
            if (kind, ram, length) != (expected, dst, size):
                raise ValueError(f"PI {expected} does not match issue")
            times.append(tick)
        finished, joined = times
        if not start <= finished <= joined <= bounds[phase + 1]:
            raise ValueError("PI completion order or phase mismatch")
        counts.update(joins=1, joined_bytes=size, issue_to_finish=finished - start,
                      finish_to_idle=joined - finished)
    if next(events, None) is not None:
        raise ValueError("extra PI completion")
    return [dict(row) for row in results]


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
