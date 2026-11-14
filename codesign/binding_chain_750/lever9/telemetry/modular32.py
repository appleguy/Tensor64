"""Conditional modular-32 arithmetic, NOT a capture or chronology verifier.

Arguments are assumptions, not evidence. The caller must independently prove
sample ordering, continuity/no reset, whole-scope coverage and the bound. This
module is deliberately not wired into require_chronology.
"""
MODULUS = 1 << 32
NANOSECONDS = 1_000_000_000


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError('invalid ' + name)
    return value


def minimum_sum(samples):
    """Modular minimum for ordered raw samples (ordering is assumed)."""
    if not isinstance(samples, (tuple, list)) or len(samples) < 2:
        raise ValueError('at least two samples required')
    for value in samples:
        _integer(value, 'sample', maximum=MODULUS - 1)
    return sum((b - a) % MODULUS for a, b in zip(samples, samples[1:]))


def check(samples, *, duration_ns, frequency_num, frequency_den, uncertainty_ns):
    """Check inequality under unverified assumptions, not a certificate.

    duration_ns brackets the entire scope, uncertainty_ns is extra duration,
    and frequency_num/den is an independent upper bound in ticks/sec. Integers
    only; ceiling rounds the upper tick bound conservatively.
    """
    s = minimum_sum(samples)
    return check_summary(samples[0], samples[-1], len(samples), s,
                         duration_ns=duration_ns, frequency_num=frequency_num,
                         frequency_den=frequency_den, uncertainty_ns=uncertainty_ns)


def check_summary(first, last, count, minimum_ticks, *, duration_ns,
                  frequency_num, frequency_den, uncertainty_ns):
    """Check a bounded producer summary; completeness remains an assumption."""
    _integer(first, 'first', maximum=MODULUS - 1)
    _integer(last, 'last', maximum=MODULUS - 1)
    count = _integer(count, 'count', 2, MODULUS - 1)
    s = _integer(minimum_ticks, 'minimum', maximum=(1 << 64) - 1)
    if s > (count - 1) * (MODULUS - 1) or s % MODULUS != (last - first) % MODULUS:
        raise ValueError('inconsistent summary')
    if s == 0:
        raise ValueError('zero elapsed minimum is not useful evidence')
    d = _integer(duration_ns, 'duration', 1)
    u = _integer(uncertainty_ns, 'uncertainty')
    n = _integer(frequency_num, 'frequency numerator', 1)
    den = _integer(frequency_den, 'frequency denominator', 1) * NANOSECONDS
    upper = ((d + u) * n + den - 1) // den
    if not s <= upper < s + MODULUS:
        raise ValueError('bound cannot exclude a missed wrap')
    return {'minimum_ticks': s, 'upper_ticks': upper,
            'conditional_no_missed_wrap': True, 'chronology_verified': False,
            'physical_provenance_verified': False}
