"""Coarse ring-policy sensitivity model, not a cycle-level N64 simulator.

The four busy-chain bins identify PI-chain pending vs CPU queue-wait, NOT
exclusive PI, CPU, SP DMA or RSP service.  Uniform visits and PI transfers
are assumptions. A fitted fixed residual includes all omitted work; it is
not a transferable kernel calibration. Frozen Tick paths remain unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass

# G3_BUSY_CHAIN telemetry, ticks over 128 tokens, 46.875 MHz.
BINS_TICKS = (1041108571, 899447669, 2255262403, 2018257410)
HZ = 46_875_000
TOKENS = 128
BINS_MS = tuple(x * 1000 / HZ / TOKENS for x in BINS_TICKS)
LEAN_MS = 1031.5893715
V13_MS = 1070.1545543
V13_FAST_MS = 1025.7873321666668
FAST_RATIO = 0.7640554533489015
STRICT = 7_597_480
LEAN_HIGHWATER = 7_551_096
# 4,136,064 B three-slot ring / 3, from the prior ctx256 builder report.
SLOT_BYTES = 1_378_688

@dataclass(frozen=True)
class RingRun:
    periods: tuple[float, ...]
    bins_ms: tuple[float, float, float, float]


def simulate_ring(slots: int, cpu_ms: float, wait_ms: float, pi_ms: float,
                  *, tokens: int = 20, cpu_before: float = 1.0, fast_loads=frozenset(range(10)),
                  extra_prefetch_bytes: int = 0) -> RingRun:
    """Event-driven G5 x 2 layers x R2 ring, equal cost per visit/load.

    One PI at a time. Loads are first-use ordered, slot k%slots can be
    overwritten only after its previous layer's second visit completes.
    The CPU issues a pass after its weight DMA completes, then executes CPU
    work and waits for the RSP queue. An extra staging buffer may hold a
    prefix of the next first-use load, even across token boundaries.
    Copying the staged prefix into its final slot is assumed free. A wait is *not* assigned to RSP or SP
    service. Two-token warmup is excluded from returned periods/bins.
    """
    if slots not in (2, 3) or min(cpu_ms, wait_ms, pi_ms) <= 0 or tokens < 6 or not 0 <= cpu_before <= 1 or type(extra_prefetch_bytes) is not int or not 0 <= extra_prefetch_bytes <= SLOT_BYTES:
        raise ValueError('invalid ring configuration')
    now = 0.0
    next_load = 0
    total = tokens * 10
    completed = set()
    retired = set()
    pi = None
    partial = 0
    bins = [0.0] * 4
    periods = []
    accounting = False
    wait = False

    def issue():
        nonlocal next_load, pi, partial
        while pi is None and next_load < total:
            free = next_load < slots or next_load - slots in retired
            if free and partial == SLOT_BYTES:
                completed.add(next_load)
                next_load += 1
                partial = 0
                continue
            if free:
                size = SLOT_BYTES - partial
                kind = 'finish'
            elif extra_prefetch_bytes and not partial:
                size = min(extra_prefetch_bytes, SLOT_BYTES)
                kind = 'partial'
            else:
                break
            ratio = 1.0 if next_load % 10 in fast_loads else 1.0 / FAST_RATIO
            pi = (next_load, now + pi_ms * ratio * size / SLOT_BYTES, size, kind)


    def advance(end):
        nonlocal now, pi, partial, next_load
        while now < end - 1e-10:
            boundary = min(end, pi[1]) if pi else end
            if accounting:
                bins[(2 if pi else 0) | int(wait)] += boundary - now
            now = boundary
            if pi and pi[1] <= now + 1e-10:
                load, _, size, kind = pi
                pi = None
                if kind == 'partial':
                    partial += size
                else:
                    completed.add(load)
                    next_load += 1
                    partial = 0
                issue()

    issue()
    for token in range(tokens):
        accounting = 2 <= token < tokens - 2
        start = now
        for group in range(5):
            for loop in range(2):
                for layer in range(2):
                    k = token * 10 + 2 * group + layer
                    while k not in completed:
                        if pi is None:
                            raise RuntimeError('ring deadlock')
                        advance(pi[1])
                    advance(now + cpu_ms * cpu_before)
                    wait = True
                    advance(now + wait_ms)
                    wait = False
                    advance(now + cpu_ms * (1 - cpu_before))
                    if loop == 1:
                        retired.add(k)
                        issue()
        if accounting:
            periods.append(now - start)
    n = tokens - 4
    return RingRun(tuple(periods), tuple(x / n for x in bins))


def calibrate():
    """Fit a fixed residual to lean and retain a broad CPU-work bracket.

    Endpoint assumes all PI-idle/non-RSP-wait time could be PI fences or
    other unmodeled stalls. This bracket is a sensitivity scenario, not CI.
    """
    pi = (BINS_MS[2] + BINS_MS[3]) / 10
    wait = (BINS_MS[1] + BINS_MS[3]) / 20
    cpu = (BINS_MS[0] + BINS_MS[2]) / 20
    variants = []
    lo, hi = 0.5, 1.0
    for _ in range(36):
        mid = (lo + hi) / 2
        if simulate_ring(3, cpu, wait, pi, cpu_before=mid).bins_ms[0] > BINS_MS[0]:
            lo = mid
        else:
            hi = mid
    fraction = (lo + hi) / 2
    for c in (BINS_MS[2] / 20, cpu):
        base = simulate_ring(3, c, wait, pi, cpu_before=fraction)
        two = simulate_ring(2, c, wait, pi, cpu_before=fraction)
        baseline = sum(base.periods) / len(base.periods)
        ring2 = sum(two.periods) / len(two.periods)
        residual = LEAN_MS - baseline
        variants.append({'cpu_ms_per_visit': c, 'pi_ms_per_load': pi,
                         'wait_ms_per_visit': wait, 'raw_3slot_ms': baseline,
                         'residual_ms': residual, 'raw_3slot_bins_ms': base.bins_ms,
                         'predicted_2slot_ms': ring2 + residual})
    # Fit a single contention coefficient to the independent v13 ctrl/fast
    # whole-token delta; workload transfer to lean is a what-if, not evidence.
    base = variants[-1]
    target = V13_MS - V13_FAST_MS
    raw_fast = base['raw_3slot_ms']
    low_gamma, high_gamma = 0.0, 1.0
    for _ in range(36):
        gamma = (low_gamma + high_gamma) / 2
        cctrl = cpu + gamma * pi * (1 / FAST_RATIO - 1) / 2
        run = simulate_ring(3, cctrl, wait, pi, cpu_before=fraction, fast_loads=frozenset())
        diff = sum(run.periods) / len(run.periods) - raw_fast
        if diff < target: low_gamma = gamma
        else: high_gamma = gamma
    gamma = (low_gamma + high_gamma) / 2
    return {'contention_coefficient': gamma, 'v13_offset_ms': V13_FAST_MS - raw_fast,
            'v13_fast_fitted_ms': V13_MS - diff,
            'evidence': 'EXTRAPOLATED', 'busy_bins_target_ms': BINS_MS,
            'lean_ms': LEAN_MS, 'cpu_before_fraction': fraction, 'v13_ms': V13_MS, 'v13_fast_ms': V13_FAST_MS,
            'fast_pi_ratio': FAST_RATIO, 'variants': variants,
            'strict_headroom_sampled_bytes': STRICT - LEAN_HIGHWATER}


def prefetch_prediction(slots, extra_bytes):
    """Partial weight prefix policy; optimistic free staging copy and no ISR cost."""
    cal = calibrate()
    predictions = []
    for v in cal['variants']:
        run = simulate_ring(slots, v['cpu_ms_per_visit'], v['wait_ms_per_visit'],
                            v['pi_ms_per_load'], cpu_before=cal['cpu_before_fraction'],
                            extra_prefetch_bytes=extra_bytes)
        predictions.append(sum(run.periods)/len(run.periods) + v['residual_ms'])
    sample = LEAN_HIGHWATER if slots == 3 else 6_172_392
    return {'slots': slots, 'extra_bytes': extra_bytes,
            'required_freed_bytes': max(0, sample + extra_bytes - STRICT),
            'point_ms': predictions[-1], 'sensitivity_ms': [min(predictions),max(predictions)],
            'saving_ms': LEAN_MS - predictions[-1], 'evidence': 'EXTRAPOLATED'}


def prefetch_curve():
    """Three-slot prefix curve; >headroom requires unproven memory releases."""
    return [prefetch_prediction(3, extra) for extra in
            (0, STRICT-LEAN_HIGHWATER, 128*1024, 256*1024, 512*1024, SLOT_BYTES)]


def fast_scenario(fast_loads):
    """Transfer a v13-fitted contention factor to lean; switches cost zero.

    Each normal transfer is assumed to add an equal share of the calibrated
    contention. The measured lean baseline already runs all transfers fast. This is not established by the joint-busy counters.
    """
    fast_loads = frozenset(fast_loads)
    if not fast_loads <= set(range(10)):
        raise ValueError('invalid load index')
    cal = calibrate()
    v = cal['variants'][-1]
    cpu = v['cpu_ms_per_visit'] + cal['contention_coefficient'] * v['pi_ms_per_load'] * (1 / FAST_RATIO - 1) / 2 * (10-len(fast_loads))/10
    run = simulate_ring(3, cpu, v['wait_ms_per_visit'], v['pi_ms_per_load'],
                        cpu_before=cal['cpu_before_fraction'], fast_loads=fast_loads)
    return sum(run.periods)/len(run.periods) + v['residual_ms']


if __name__ == '__main__':
    import json
    print(json.dumps(calibrate(), indent=2))
