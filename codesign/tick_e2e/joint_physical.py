"""Assign complete linked landing slots to live Tick transfers.

Only addresses vary inside a scheduled wave. A slot is owned from controller
submission (before cache maintenance) through the last release, including its
padding. Assembly groups move together. Times and costs come from the caller.
"""
from dataclasses import dataclass, replace

from codesign.tick_e2e import joint_assembly, joint_guest as guest, joint_homes as jh
from codesign.tick_e2e import joint_precision as jp, layer_serial, placement, precision_check


@dataclass(frozen=True)
class _Use:
    start: int
    end: int
    first: int
    last: int
    # Each option binds the complete group, in request order.
    options: tuple


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def linked(spec, links, symbols, *, fixed=()):
    """Intersect admitted tuples with actual symbol maps, never mix two links.

    Each map contains half-open byte ranges. A payload may use a prefix of a
    larger symbol. The adapter identifies aliases and the fixed image symbols
    used by the trace. This function cannot grant any additional memory.
    """
    if not links or len(symbols) != len(spec.envelopes):
        raise ValueError("missing image or landing symbol")
    identity = tuple(links[0][k] for k in fixed)
    if any(tuple(link[k] for k in fixed) != identity for link in links):
        raise ValueError("different fixed images require separate trace bindings")
    layouts = tuple((label, windows) for label, windows in spec.layouts
                    if any(all(link[k][0] == a < b <= link[k][1]
                               for k, (a, b) in zip(symbols, windows, strict=True))
                           for link in links))
    if not layouts:
        raise ValueError("no complete linked landing tuple")
    return replace(spec, layouts=layouts)


def _fixed(wave, plan, detail, occupied, geometry):
    """Check fixed owners against each other, even in the absence of traffic."""
    owners = list(occupied)
    for row in detail.get("homes", ()):
        a = row["address"]
        owners.append(jh.Home(row["id"], a, row["size"], (a,), space=row["space"],
                                 birth=row.get("birth", ""), release=row.get("release", "")))
    buffers, spaces, ranges = [], {}, []
    capacity = {"rdram": geometry.base + geometry.banks * geometry.bank_bytes,
                "dmem": 4096, "imem": 4096}
    for h in owners:
        if (h.choices != (h.existing,) or h.space not in capacity or
                h.space == "rdram" and h.existing < geometry.base):
            raise ValueError("expected a fixed home in the selected address domain: " + h.name)
        start, end = h.birth or wave.entry, h.release or wave.boundary
        buffers.append(placement.Buffer(h.name, h.size, h.align, start, end,
                                         fixed_address=h.existing))
        spaces[h.name] = h.space
        if h.space == "rdram":
            ranges.append((start, end, (h.existing, h.existing + h.size)))
    placement.verify_joint_placement(
        plan.graph, {}, plan.witness, buffers, capacity,
        {b.name: b.fixed_address for b in buffers},
        memory_spaces=spaces, event_prices=plan.event_prices)
    return ranges


def _uses(seed, wave, plan, guards, fixed, actions):
    """Match the payload lifetime to the controller as well as the Tick clock."""
    reservations = {r.id: r for r in plan.reservations}
    transfers = {t.id: t for t in plan.transfers}
    grant = wave.grants["rdram"]
    slots = [(lo - left, hi + right)
             for (lo, hi), (left, right) in zip(grant.windows, guards, strict=True)]
    positions = {(i, op): n for n, (i, op, _, _) in enumerate(actions)}
    times = plan.witness
    dependencies = {e.id: e.prerequisites for e in plan.graph.events}

    def precedes(release, acquire):
        # An external user may relinquish a slot at the same clock edge,
        # but elapsed time alone cannot be lowered to a runtime fence.
        if times[release].end > times[acquire].start:
            return False
        seen, todo = set(), [acquire]
        while todo:
            event = todo.pop()
            if event in seen:
                continue
            seen.add(event)
            for pred in dependencies[event]:
                if pred == release:
                    return True
                if times[pred].end >= times[release].end:
                    todo.append(pred)
        return False

    if wave.assembly:
        groups = joint_assembly.groups(wave)
    else:
        groups = (((t.id,), t.consumers,
                   {i: {t.id: lo} for i, (lo, hi) in enumerate(grant.windows)
                    if lo + reservations[t.ram].size <= hi})
                  for t in plan.transfers)
    cursor = 0
    for keys, _, variants in groups:
        parts = [reservations[transfers[k].ram] for k in keys]
        # The PI transfer owns its destination during the post, even though
        # Tick's payload-only reservation begins at pi_issue.
        starts = [r.acquire if wave.assembly or wave.pages else
                  k + (".arm" if wave.ring else ".post") for k, r in zip(keys, parts)]
        begin = min(times[k].start for k in starts)
        end = max(times[r.release].end for r in parts)
        indices = range(cursor, cursor + len(keys))
        first = min(positions[i, "PI_ISSUE"] for i in indices)
        last = max(positions[i, "RELEASE"] for i in indices)
        cursor += len(keys)
        prior = tuple(guest.slot(seed.grants["rdram"], r.address, r.size) for r in parts)
        occupied = [span for birth, release, span in fixed
                    if not (all(precedes(release, k) for k in starts) or
                            all(precedes(r.release, birth) for r in parts))]
        options = []
        for mapping in variants.values():
            addresses = tuple(mapping[k] for k in keys)
            ids = tuple(guest.slot(grant, a, r.size) for a, r in zip(addresses, parts))
            if wave.ring and ids != prior:  # The LIST ABI fixes ordinal % width.
                continue
            banks = frozenset(ids)
            if not any(_overlap(slots[i], span) for i in banks for span in occupied):
                options.append((ids != prior, banks, addresses))
        options.sort(key=lambda x: x[0])
        yield _Use(begin, end, first, last, tuple(options))


def _assign(uses, limit):
    """Bounded, incumbent-first enumeration. Avoid recursion on long waves."""
    if not uses or any(not u.options for u in uses):
        return
    # Slots in one linked tuple are disjoint after guard expansion (jp.bind).
    # Time alone is insufficient when emitted operations tie at one tick.
    previous = []
    active = []
    # Request order may differ from issue order. Retire a use only if all
    # remaining requests begin after it in both the witness and emitted code.
    from itertools import accumulate
    starts = list(accumulate((u.start for u in reversed(uses)), min))[::-1]
    firsts = list(accumulate((u.first for u in reversed(uses)), min))[::-1]
    for i, u in enumerate(uses):
        active = [j for j in active if uses[j].end > starts[i] or uses[j].last >= firsts[i]]
        previous.append(tuple(j for j in active
                              if not (uses[j].end <= u.start and uses[j].last < u.first
                                      or u.end <= uses[j].start and u.last < uses[j].first)))
        active.append(i)
    chosen = []
    stack = [iter(uses[0].options)]
    budget = limit * (len(uses) + sum(len(u.options) for u in uses))
    while stack:
        i = len(stack) - 1
        option = next(stack[-1], None)
        if option is None:
            stack.pop()
            if chosen:
                chosen.pop()
            continue
        budget -= 1
        if budget < 0:
            yield None
            return
        if any(option[1] & chosen[j][1] for j in previous[i]):
            continue
        chosen.append(option)
        if len(chosen) == len(uses):
            yield tuple(a for _, _, addresses in chosen for a in addresses)
            chosen.pop()
        else:
            stack.append(iter(uses[i + 1].options))


def _materialize(wave, plan, detail, spec, addresses, label, early):
    """Rebuild release edges, lease bindings, placement and actions as a unit."""
    dest = {t.ram: a for t, a in zip(plan.transfers, addresses, strict=True)}
    def move(r):
        if r.space != "rdram":
            return r
        a = dest[r.id]
        return replace(r, address=a, range=wave.grants["rdram"].bounds(a, r.size))
    placed = tuple(map(move, plan.reservations))
    p = layer_serial._assemble(plan.graph, plan.event_prices, plan.witness, plan.result,
                               plan.transfers, placed, plan.evictions, plan.groups,
                               plan.decision, wave.policy, wave.grants, wave.carry)
    actions = guest.emit(wave, p)
    d = dict(detail, actions=actions)
    d.pop("precision", None)  # A seed's address table no longer describes this plan.
    d.pop("physical", None)
    trace = tuple(spec.trace(wave, p, d))
    # Reject traces pinned to old addresses, even if their aggregate cost ties.
    expected = sorted((p.witness[t.events["pi_issue"]].start,
                       p.witness[t.events["pi_issue"]].end, a, t.band.pi_bytes)
                      for t, a in zip(p.transfers, addresses))
    if sorted((a.begin, a.end, a.address, a.size) for a in trace if a.op == "PI") != expected:
        raise ValueError("PI trace disagrees with plan destinations or intervals")
    cache, rows = {}, {}
    metrics = jp.metrics(spec.geometry, trace, cache=cache, rows=rows)
    precision_check.check(spec.geometry, trace, metrics, final=(cache, rows))
    row = dict(label=label, program=d.get("program"), windows=wave.grants["rdram"].windows,
               early=early, wall=p.result.makespan, metrics=metrics, destinations=addresses)
    return wave, p, d, row


def _choices(wave, plan, detail, spec, occupied, limit, exclusions, early):
    actions = guest.emit(wave, plan)
    if (any(r.incoming or r.retained for r in plan.reservations if r.space == "rdram")
            or wave.grants["rdram"].guard_before or wave.grants["rdram"].guard_after):
        raise ValueError("requires transient guest slots with padding in Precision.guards")
    fixed = _fixed(wave, plan, detail, occupied, spec.geometry)
    def stream(bound, label):
        uses = tuple(_uses(wave, bound, plan, spec.guards, fixed, actions))
        for addresses in _assign(uses, limit):
            yield (None if addresses is None else
                   _materialize(bound, plan, detail, spec, addresses, label, early))
    # If the current tuple is still admitted it gets the first attempt, so
    # jp.choose's timeout fallback keeps a checked incumbent.
    current = wave.grants["rdram"].windows
    for label, windows in sorted(spec.layouts, key=lambda pair: pair[1] != current):
        try:
            bound = jp.bind(wave, spec, windows, exclusions)
        except ValueError as exc:
            if str(exc) not in ("unadmitted landing", "overlapping guarded landings"):
                raise
            continue
        yield stream(bound, label)


def _choose(streams, spec, limit):
    """Visit each link and schedule before deeper branches of the same one."""
    if limit < 1 or spec.seconds < 0 or not spec.layouts:
        raise ValueError("missing layout or budget")
    streams = list(streams)
    candidates, truncated = [], False
    while streams and len(candidates) < limit:
        remaining = []
        for stream in streams:
            if len(candidates) == limit:
                truncated = True
                break
            try:
                item = next(stream)
            except StopIteration:
                continue
            if item is None:
                truncated = True
                continue
            candidates.append(item)
            remaining.append(stream)
        streams = remaining
    if not candidates:
        raise ValueError("no legal physical landing allocation found within budget")
    rows = [c[3] for c in candidates]
    index, status = jp.choose(rows, spec.prices, spec.seconds)
    wave, plan, detail, row = candidates[index]
    audit = dict(index=index, status=status, truncated=truncated or bool(streams),
                 prices=spec.prices, rows=rows, destinations=row["destinations"])
    return wave, plan, dict(detail, physical=audit)


def allocate(wave, plan, detail, spec, *, occupied=(), limit=128, exclusions=()):
    """Reuse an admitted schedule. Pass extra live Home owners in occupied."""
    return _choose(_choices(wave, plan, detail, spec, occupied, limit, exclusions,
                            bool(wave.eligible)), spec, limit)


def select(wave, homes, programs, spec, *, occupied=(), limit=128, exclusions=(), **options):
    """Return (bound_wave, verified_plan, detail) for complete linked candidates."""
    if not programs or options.get("prepaid") and len(programs) != 1:
        raise ValueError("expected linked programs or a single prepaid image")
    if any(h.choices != (h.existing,) for h in homes) or options.get("layouts"):
        raise ValueError("bind each complete fixed image separately")
    occupied = tuple(occupied)
    def streams():
        for program in programs:
            imem = tuple(jh.Home("imem." + w.name, w.start_bytes, w.size_bytes,
                                    (w.start_bytes,), space="imem") for w in program.windows)
            # A program claims each IMEM window for the whole wave. Another
            # linked program may avoid this conflict even if this one fails.
            if any(owner.space == "imem" and
                   _overlap((owner.existing, owner.existing + owner.size),
                            (win.existing, win.existing + win.size))
                   for owner in occupied for win in imem):
                continue
            modes = (True, False) if wave.eligible and not (wave.ring or wave.pages) else (bool(wave.eligible),)
            for early in modes:
                seed = wave if early else replace(wave, eligible=frozenset())
                detail, plan = jh.select(seed, homes, (program,), exclusions=exclusions,
                                            limit=1, **options)
                yield from _choices(seed, plan, detail, spec, (*occupied, *imem),
                                    limit, exclusions, early)
    return _choose(streams(), spec, limit)


# Author · physical-memory · Codex GPT-6 · 01a2c2ee-ba17-7383-96e0-4ad9f27eedcf · trial-r79.1
