"""Project a resident PI horizon into the independent Dec 17–18 replay.

Use the original check.py on PYTHONPATH. Its N1 cartridge packing and CPU
issue constants are inapplicable to resident sources. Supply actual physical
ranges here and keep the issue, join and use intervals in integer Tick units.
Do not interpret the historical checker's converted time as milliseconds.
"""


def _span(grant, reservation, size):
    a = reservation.address - grant.guard_before
    b = reservation.address + size + grant.guard_after
    if (size <= 0 or reservation.size != size or reservation.address % grant.align
            or reservation.range != (a, b)
            or not any(lo <= a and b <= hi for lo, hi in grant.windows)
            or any(lo < b and a < hi for lo, hi in grant.exclusions)):
        raise ValueError(f"outside the transfer grant: {reservation.id}")
    return reservation.address


def resident_inputs(result, base, capacity):
    """Flatten closed waves of PI loads and serial consumers, preserving gaps."""
    z = dict(ops=[], blocks=[], issue=0, cap=capacity)
    plan = dict(start={}, late={}, loads=[], addr=[])
    elapsed = 0
    for index, (wave, p, _) in enumerate(result.waves):
        reservations = {r.id: r for r in p.reservations}
        if (len(reservations) != len(p.reservations) or
                tuple((t.id, t.band, t.consumers) for t in p.transfers) !=
                tuple((r.id, r.band, r.consumers) for r in wave.requests)):
            raise ValueError("changed transfer sequence")
        for t in p.transfers:
            if t.mode != "cart_hit" or not t.consumers:
                raise ValueError("requires resident PI and an explicit consumer")
            src, dst = reservations[t.cart], reservations[t.ram]
            if (src.band != t.band or dst.band != t.band
                    or src.space != "cart" or dst.space != "rdram"):
                raise ValueError("changed payload identity")
            cart = _span(wave.grants["cart"], src, t.band.sd_bytes or t.band.pi_bytes)
            if (t.band.pi_offset < 0 or t.band.pi_offset + t.band.pi_bytes > src.size
                    or not any(c.band == t.band and c.address == cart for c in wave.carry)):
                raise ValueError("missing incoming PI source")
            address = _span(wave.grants["rdram"], dst, t.band.pi_bytes)
            pi = p.witness[t.events["pi_issue"]]
            join = p.witness[t.events["pi_join"]]
            ready = p.witness[t.events["ram_ready"]]
            release = p.witness[t.events["ram_release"]]
            uses = [p.witness[c] for c in t.consumers]
            if not (0 <= pi.start < pi.end <= join.start <= join.end <= ready.end
                    <= uses[0].start and uses[-1].end <= release.end <= p.result.makespan):
                raise ValueError("unjoined PI or premature release")
            key = f"{index}/{t.id}"
            # Count the actual join in CPU ownership, not in PI service.
            def event(name, unit, start, end):
                if name in plan["start"] or end < start:
                    raise ValueError("duplicate or reversed event")
                plan["start"][name] = elapsed + start
                z["ops"].append(dict(id=name, dur=end-start, deps=[], unit=unit, flex=False))
            if join.end > join.start:
                event(key+"/join", "CPU", join.start, join.end)
            names = []
            for i, use in enumerate(uses):
                names.append(f"{key}/use{i}")
                event(names[-1], "RSP", use.start, use.end)
            if release.end > uses[-1].end:
                names.append(key+"/hold")
                event(names[-1], key+"/lease", uses[-1].end, release.end)
            z["blocks"].append(dict(id=key, bytes=t.band.pi_bytes, force=True,
                                    pi=pi.end-pi.start, after=None, uses=names))
            plan["addr"].append(address-base)
            plan["loads"].append((key, 0, elapsed+pi.start))
        elapsed += p.result.makespan
    return z, plan


def replay(checker, result, base, capacity):
    if not __debug__:
        raise RuntimeError("the original checker needs Python assertions")
    z, plan = resident_inputs(result, base, capacity)
    stats = checker.check(z, plan)
    return dict(transfers=len(plan["loads"]), peak_bytes=stats["peak"],
                pi_bytes=sum(b["bytes"] for b in z["blocks"]))
