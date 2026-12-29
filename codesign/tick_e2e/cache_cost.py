"""Instruction-count and bounded-price helpers for verified joint_cache plans."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from codesign.tick_e2e import joint_cache


def work(plan):
    """Count line instructions separately from spans and ordered fences."""
    out = Counter()
    for boundary in plan.boundaries:
        phase = boundary.phase.name
        out[phase, "fence"] += 1
        for action in boundary.actions:
            if action.address % joint_cache.LINE or action.size <= 0 or action.size % joint_cache.LINE:
                raise ValueError("cache action is not a whole-line range")
            out[phase, "span"] += 1
            out[phase, action.op.name] += action.size // joint_cache.LINE
    return out


def subset_visits(histogram, calls):
    """Extrema when only the whole-population histogram and subset size are known."""
    if (not 0 <= calls <= sum(histogram.values()) or
            any(lines < 0 or count < 0 for lines, count in histogram.items())):
        raise ValueError("invalid visit histogram or subset size")

    def extreme(reverse):
        left = calls
        result = 0
        for lines, count in sorted(histogram.items(), reverse=reverse):
            take = min(left, count)
            result += take * lines
            left -= take
        return result

    return extreme(False), extreme(True)


@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    def __post_init__(self):
        if not (0 <= self.low <= self.high and isfinite(self.high)):
            raise ValueError("expected nonnegative finite ordered rates")


def price(counts, rates):
    """Price line visits, per-span overhead and fences with explicit tick rates.

    Return None if any used quantity has no rate. A caller can explicitly set
    a rate to zero for a sensitivity calculation.
    """
    if any(count < 0 for count in counts.values()):
        raise ValueError("negative cache work")
    active = {key: count for key, count in counts.items() if count}
    if active.keys() - rates.keys():
        return None
    return Interval(sum(count * rates[key].low for key, count in active.items()),
                    sum(count * rates[key].high for key, count in active.items()))


def choice(candidate, incumbent):
    """Return a strict interval winner, or None for overlap or missing prices."""
    if candidate is not None and incumbent is not None:
        if candidate.high < incumbent.low:
            return "candidate"
        if incumbent.high < candidate.low:
            return "incumbent"
    return None


def loop_issue_floor(lines, spans, *, body, skipped_first, issues_per_tick):
    """Single-issue floor from a linked loop body, excluding entry and stalls."""
    if (not 0 <= spans <= lines or not 0 <= skipped_first < body or issues_per_tick <= 0):
        raise ValueError("invalid linked loop shape")
    return (body * lines - skipped_first * spans) / issues_per_tick
