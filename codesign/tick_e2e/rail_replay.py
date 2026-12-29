"""Compare observed media and DMA operations with a bound execution plan.

Trace order establishes which staged data the DMA could read. Membership is
checked per phase, including multiplicity, with no assumption about route order.
This checks issue addresses and sizes. Ready, joins and release require their
own observations.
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


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
