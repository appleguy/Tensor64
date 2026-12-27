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


@dataclass(frozen=True)
class Budget:
    """Bounded online state. A strike is a consecutive *expensive* miss."""
    count: int
    clean: int = 0
    strikes: int = 0


@dataclass(frozen=True)
class Price:
    """Accrued cost of giving up the last j slots, in the observer's clock.

    charge[0] is zero. An unpriced slot below this list must never be cut.
    Prices are integers computed offline. Only the elapsed drain between
    the first and last successful status transactions enters the decision.
    """
    capacity: int
    charge: tuple
    probe: int = 4
    patience: int = 1
    retry_once: bool = False

    def __post_init__(self):
        if (min(self.probe, self.patience) < 1 or
                not 1 <= len(self.charge) <= self.capacity or self.charge[0] or
                any(type(c) is not int for c in self.charge) or
                any(b < a for a,b in zip(self.charge, self.charge[1:]))):
            raise ValueError("need cumulative nonnegative prices and a positive issue floor")

    def after(self, state, ready, drain):
        """Update after joining the issued jobs. No future cost or demand input."""
        n = state.count
        skipped = self.capacity - n
        if (not 0 <= skipped < len(self.charge) or not 0 <= ready <= n
                or drain < 0 or (ready == n and drain)
                or not 0 <= state.strikes < self.patience
                or not 0 <= state.clean < self.probe):
            raise ValueError("inconsistent issue, elapsed time or state")
        if ready == n:
            if not skipped:
                return Budget(n)
            if state.clean + 1 >= self.probe:
                # A single trial at the new depth can remember that it
                # failed before. An on-time response clears the evidence.
                return Budget(n + 1, strikes=self.patience-1 if self.retry_once else 0)
            return Budget(n, state.clean + 1)
        # Use as many of the late slots as the exposed delay paid for.
        # A tie keeps the useful traffic. Never infer a delay from an
        # unissued slot, or allow a late but cheap miss to count as clean.
        for cut in range(min(self.capacity-ready, len(self.charge)-1), skipped, -1):
            if drain > self.charge[cut] - self.charge[skipped]:
                if state.strikes + 1 < self.patience:
                    return Budget(n, strikes=state.strikes + 1)
                return Budget(self.capacity - cut)
        return Budget(n)
