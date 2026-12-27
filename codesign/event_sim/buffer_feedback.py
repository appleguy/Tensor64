"""Online issue limits for repeated buffered windows with an in-order queue.

The caller supplies the number of this publication's jobs observed ready at
the normal first check. The issue decision never uses a future transfer
duration, a raw trace event, or an actual demand ID. Reserved addresses
remain fixed and are released by the caller only after all readers finish.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    count: int
    clean: int = 0
    interval: int = 0


def after(current, ready, capacity, *, probe=32, direct=False, backoff=False):
    """Choose the *next* window's limit. Probe one extra job after clean reads.

    A direct reaction uses the number already visible. The gradual version
    gives up one job per miss. Keep a single job as the minimum probe. An
    optional exponential backoff slows renewed probes on repeated misses.
    """
    n = current.count
    if not 0 <= ready <= n <= capacity or n < 1 or probe < 1:
        raise ValueError("invalid completion or issue limit")
    period = current.interval or probe
    if ready < n:
        if backoff:
            period = min(64, period*2)
        return Limit(max(1,ready if direct else n-1), 0, period)
    if n == capacity:
        return Limit(n, 0, probe)
    if current.clean+1 >= period:
        return Limit(n+1, 0, max(probe,period//2) if backoff and n+1 < capacity else period)
    return Limit(n, current.clean+1, period)
