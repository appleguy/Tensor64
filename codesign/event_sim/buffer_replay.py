"""Recover slot lifetimes from a Tick schedule or Image C band ledger.

Intervals are half-open and use the input clock. Only combine intervals
sharing a clock and origin. One unit is one interchangeable slot in that
pool. Absolute addresses identify the original placement, not permission
to move a buffer without re-pricing the schedule.
"""
from dataclasses import dataclass

from .band_events import pi_interval, validate
from .buffer_search import Lease


@dataclass(frozen=True, slots=True)
class LiveBuffer:
    owner: str
    lease: Lease
    slot: int | None
    address: int | None = None


def cart_buffers(spans, refills, *, addresses=None):
    """One SD destination from the start of publication through the final PI ACK."""
    released = {}
    live = []
    for refill in refills:
        slot, name = refill["slot"], refill["publish"]
        start = spans[name].start
        end = max(spans[reader].end for reader in refill["readers"])
        if start < released.get(slot, 0):
            raise ValueError("refill overlaps a live cart slot")
        released[slot] = end
        address = None if addresses is None else addresses[slot]
        live.append(LiveBuffer(name, Lease("cart", start, end), slot, address))
    return tuple(live)


def rdram_buffers(case):
    """One incoming band from earliest PI issue through the last consumer tick.

    A carried fragment belongs to the *next* consumer. Its slot can already
    be occupied while the preceding band is still running. A resident band
    with no transfer needs a separate lifetime supplied by the caller.
    """
    live = []
    for band in validate(case)["bands"]:
        if not band["pi"]:
            raise ValueError("resident band needs an explicit lifetime")
        begin, _ = pi_interval(band["pi"][0])
        lease = Lease("rdram", begin, band["consume"][1])
        live.append(LiveBuffer(f'band.{band["band"]}', lease,
                               band.get("slot"), band.get("ram")))
    return tuple(live)


def peak_live(buffers):
    """First peak per pool as (unit count, tick, buffers in use at that tick)."""
    buffers = tuple(buffers)
    events = []
    for i, b in enumerate(buffers):
        s = b.lease
        if s.end < s.begin or s.units <= 0:
            raise ValueError(f"invalid buffer lifetime for {b.owner}")
        if s.end > s.begin:
            events.extend(((s.begin, s.units, i), (s.end, -s.units, i)))
    used, peaks = {}, {}
    # Negative deltas sort first. A slot released at t is free at t.
    for tick, delta, i in sorted(events):
        pool = buffers[i].lease.pool
        used[pool] = used.get(pool, 0) + delta
        if pool not in peaks or used[pool] > peaks[pool][0]:
            peaks[pool] = (used[pool], tick)
    return {pool: (n, t, tuple(b for b in buffers if b.lease.pool == pool
                               and b.lease.begin <= t < b.lease.end))
            for pool, (n, t) in peaks.items()}


def main():
    """Report the first live set that determines each band's pool size."""
    import argparse
    from dataclasses import asdict
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", nargs="?", type=argparse.FileType("r"), default=sys.stdin,
                        help="band ledger from sc64_tail.modeled_events, default stdin")
    args = parser.parse_args()
    for name, case in json.load(args.ledger)["traces"].items():
        buffers = rdram_buffers(case)
        count, tick, owners = peak_live(buffers)["rdram"]
        print(json.dumps(dict(case=name, evidence=case["evidence"], clock_hz=case["clock_hz"],
                              bands=len(buffers), peak_slots=count, first_tick=tick,
                              live=[asdict(b) for b in owners])))


if __name__ == "__main__":
    main()
