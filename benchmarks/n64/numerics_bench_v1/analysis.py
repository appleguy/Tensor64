"""Summarize paired counter samples without confusing emulator and hardware evidence."""
from statistics import median


def summarize(pairs, counter_bits=32):
    """Return median and observed range of paired baseline-subtracted deltas.

    Each pair is ((baseline_start, baseline_end), (case_start, case_end)).
    Counters must not wrap more than once within a timed interval.
    Negative results are retained: noise can exceed the signal.
    """
    if not pairs or counter_bits < 1:
        raise ValueError("samples and a positive counter width are required")
    modulus = 1 << counter_bits
    def delta(interval):
        start, end = interval
        if not (0 <= start < modulus and 0 <= end < modulus):
            raise ValueError("counter outside its width")
        return (end - start) % modulus
    values = [delta(case) - delta(baseline) for baseline, case in pairs]
    return {"median": median(values), "min": min(values), "max": max(values),
            "count": len(values), "samples": values}
