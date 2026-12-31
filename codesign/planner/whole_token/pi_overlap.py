"""Transfer service from idle and copying probes, in microseconds."""
from bisect import bisect_left
from math import isfinite


def probe_times(samples, length):
    """Interpolate the matched size controls; reject unmeasured sizes."""
    if not samples or length < samples[0][0] or length > samples[-1][0]:
        raise ValueError("transfer size outside the probe range")
    i = bisect_left(samples, length, key=lambda row: row[0])
    size, idle, copying = samples[i]
    if size == length:
        return idle, copying
    smaller, first, second = samples[i-1]
    frac = (length-smaller)/(size-smaller)
    return first+(idle-first)*frac, second+(copying-second)*frac


def finish_transfer(start, idle_us, copying_us, copying):
    """Consume one transfer across sorted, disjoint copy intervals."""
    if not all(isfinite(time) and time > 0 for time in (idle_us, copying_us)):
        raise ValueError("PI service prices must be positive")
    speed = idle_us/copying_us
    todo = idle_us
    cursor = start
    for lo, hi in copying:
        if hi <= cursor:
            continue
        gap = max(0., lo-cursor)
        if gap >= todo:
            return cursor+todo
        todo -= gap
        cursor += gap
        during = (hi-cursor)*speed
        if during >= todo:
            return cursor+todo/speed
        todo -= during
        cursor = hi
    return cursor+todo
