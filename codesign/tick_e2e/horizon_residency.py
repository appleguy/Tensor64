"""Bounded residency neighborhoods with exact Tick address domains per candidate."""
from dataclasses import replace
from itertools import combinations
from math import comb

from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.cpsat import solve as _solve
from codesign.tick_e2e.placement import Buffer
from codesign.tick_e2e.verify_schedule import Interval

_AXIS = 1 << 32


def _neighborhood(policy, catalog, incoming, requests, budget):
    groups = (*policy.groups, *((id,) for id in sorted(
        catalog.keys() - {id for group in policy.groups for id in group})))
    demanded = {r.band.id for r in requests}
    observed = dict(policy.observed)
    units = sorted(((space, tuple(group)) for space in set(policy.retain_spaces)
                    for group in groups
                    if all(id in demanded or (space, id) in incoming for id in group)),
                   key=lambda u: (-sum(observed.get(id, 0) for id in u[1]), u))
    k = min(len(units), policy.max_resident_units)
    total = sum(comb(len(units), n) for n in range(k + 1))
    if total <= budget.max_candidates:
        order = (c for n in range(k + 1) for c in combinations(units, n))
    else:
        # Start with the control and an empty incumbent. Reopen one object
        # at a time, as in the historical planner's keep/fetch neighborhood.
        prefix = tuple(units[:k])
        order = (choice for block in (
            (prefix, ()),
            ((u,) for u in units),
            (prefix[:i] + (u,) + prefix[i + 1:] for u in units[k:] for i in range(k)),
            (prefix[:i] + prefix[i + 1:] for i in range(k)),
        ) for choice in block)
    seen = set()
    for choice in order:
        keep = frozenset((space, id) for space, group in choice for id in group)
        if keep not in seen:
            seen.add(keep)
            yield keep
            if len(seen) == budget.max_candidates:
                break


def _gaps(grant):
    for start, end in grant.windows:
        cursor = start
        for lo, hi in sorted(grant.exclusions):
            if hi <= cursor:
                continue
            if lo >= end:
                break
            if cursor < lo:
                yield cursor, lo
            cursor = max(cursor, hi)
        if cursor < end:
            yield cursor, end


def _domains(allocations, grants, incoming, fixed):
    # The same offset translates every rectangle within a space. The solver
    # address denotes the payload, while its rectangle includes both guards.
    step = grants["cart"].align
    origins = {"rdram": 0, "cart": (2 * _AXIS + step - 1) // step * step}
    domains, buffers = {}, []
    for a in allocations:
        g = grants[a.space]
        origin = origins[a.space]
        lo_bias, hi_bias = g.guard_before, a.size + g.guard_after
        spans = tuple((origin + start + lo_bias, origin + end - hi_bias)
                      for start, end in _gaps(g) if start + lo_bias + hi_bias <= end)
        key = (a.space, a.band.id)
        pin = incoming[key].address if a.incoming else fixed.get(key) if a.retained else None
        if pin is not None:
            if not g.permits(pin, a.size):
                return None
            spans = ((origin + pin, origin + pin),)
        if not spans:
            return None
        domains[a.id] = spans
        buffers.append(Buffer(a.id, lo_bias + hi_bias, g.align, a.acquire, a.release,
                              storage=a.id.removesuffix("@0")))
    capacity = origins["cart"] + _AXIS + max(g.guard_before for g in grants.values())
    return buffers, domains, origins, capacity


def _reservations(allocations, grants, incoming, addresses, origins):
    for a in allocations:
        g = grants[a.space]
        addr = addresses[a.id] - origins[a.space]
        bounds = g.bounds(addr, a.size)
        old = incoming.get((a.space, a.band.id)) if a.incoming else None
        yield jr.Reservation(a.id, a.band, a.space, addr, a.size, bounds,
                             bounds[0] if g.guard_before else None,
                             addr + a.size if g.guard_after else None,
                             a.acquire, a.ready, a.release, a.incoming, a.retained,
                             old.lease if old else None, old.ready_event if old else None)


def _early_dense(graph, requests, transfers, entry, decision):
    """Entry-authorized extents may issue before the observed-route barrier."""
    eligible = {r.id for r in requests if r.known_after == entry}
    unblocked = {t.events[k] for t in transfers if t.id in eligible
                 for k in ("sd_issue", "pi_issue") if k in t.events}
    selection = decision + ".select"
    return replace(graph, events=tuple(
        replace(e, prerequisites=tuple(d for d in e.prerequisites if d != selection))
        if e.id in unblocked else e for e in graph.events))


def verify_plan(plan, grants, *, carry=()):
    return jr.verify_plan(plan, grants, carry=carry)


def plan_decision(base, prices, requests, grants, *, entry, boundary, decision,
                  known, carry=(), policy=jr.Policy(), budget=jr.Budget(), shared_bus=True):
    """Same seam as joint_residency. Here online evaluates residency neighborhoods.

    The request table is only the admitted wave. A request whose knowledge fence
    is entry denotes a physically known extent eligible for early issue.
    """
    if not isinstance(decision, str) or not decision.strip() or type(shared_bus) is not bool:
        raise ValueError("invalid decision ID or bus policy")
    requests, known, carry = tuple(requests), frozenset(known), tuple(carry)
    catalog, incoming, fixed = jr._input(base, prices, requests, grants, entry, boundary,
                                        known, carry, policy, budget)
    control = jr._goals(policy, catalog, incoming, requests)
    first = next(control)  # Reuse policy and atomic group validation.
    choices = (_neighborhood(policy, catalog, incoming, requests, budget)
               if policy.mode == "online" else (first,))
    best, tried, unknown = None, 0, 0
    observed = dict(policy.observed)
    for keep in choices:
        built = jr._build(base, prices, requests, entry, boundary, known, incoming,
                          keep, decision, shared_bus, policy.groups)
        if built is None:
            continue
        graph, all_prices, allocations, transfers, evictions, groups = built
        graph = _early_dense(graph, requests, transfers, entry, decision)
        address_model = _domains(allocations, grants, incoming, fixed)
        if address_model is None:
            continue
        buffers, domains, origins, cap = address_model
        tried += 1
        result = _solve(graph, {}, event_prices=all_prices, buffers=buffers, capacity=cap,
                        address_domains=domains, time_limit_seconds=budget.seconds_per_candidate)
        if result.witness is None:
            unknown += jr._unresolved(result)
            continue
        offset = result.witness[entry].start
        if offset:
            result = replace(result, witness={k: Interval(v.start - offset, v.end - offset)
                             for k, v in result.witness.items()}, makespan=result.makespan - offset)
        placed = tuple(_reservations(allocations, grants, incoming, result.placement, origins))
        graph = jr._bind_release_order(graph, placed, result.witness)
        result = replace(result, placement={b.name: b.fixed_address for b in jr._buffers(placed)})
        published = jr._published_ready(groups)
        next_carry = tuple(jr.Resident(r.space, r.band, r.address, r.id,
                                      published.get(r.id, r.ready), r.range)
                           for r in placed if r.retained)
        traffic = jr._traffic(transfers)
        candidate = jr.PlanResult(decision, policy.mode, graph, all_prices,
                                  jr._bindings(transfers, placed, groups), result, transfers,
                                  placed, evictions, groups, next_carry, traffic, tried)
        verify_plan(candidate, grants, carry=carry)
        score = (result.makespan, traffic.sd_bytes, traffic.pi_bytes,
                 -sum(observed.get(id, 0) for _, id in keep), -len(keep))
        if best is None or score < best[0]:
            best = (score, candidate)
    return jr._finish_search(best, tried, unknown)

def plan_serial_decision(*args, **kwargs):
    from .layer_serial import seeded_decision
    return seeded_decision(*args, **kwargs)


# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
