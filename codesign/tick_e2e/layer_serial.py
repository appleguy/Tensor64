"""Construct and refine a serial ordinary-reader incumbent through shared Tick."""
from dataclasses import replace
from time import monotonic

from codesign.tick_e2e import horizon_residency as hz, joint_residency as jr
from codesign.tick_e2e.cpsat import ScheduleResult
from codesign.tick_e2e.event_ir import Event
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.verify_schedule import Interval


def _ordered(graph, base, transfers, *, overlapping_consumers=False):
    original = {e.id: e for e in base.events}
    links = {}
    previous = ()
    for t in transfers:
        acquire = t.events.get("sd_issue", t.events.get("pi_issue"))
        if acquire is not None:
            links[acquire] = (*previous, *original[t.consumers[0]].prerequisites)
        if overlapping_consumers:
            if acquire is not None:
                previous = (acquire,)
        else:
            previous = t.consumers[-1:]
    return replace(graph, events=tuple(
        replace(e, prerequisites=jr._distinct((*e.prerequisites, *links.get(e.id, ()))))
        for e in graph.events))


def _serial_replay(graph, prices, placed, decision):
    # Keep only the nearest prior owner of each address fragment while
    # replaying. The canonical materializer exports all required reuse edges.
    owners = {"cart": [], "rdram": []}
    follows = {}
    for r in placed:
        lo, hi = r.range
        remnant = []
        for left, right, release in owners[r.space]:
            if left < hi and lo < right:
                follows.setdefault(r.acquire, set()).add(release)
                if left < lo:
                    remnant.append((left, lo, release))
                if hi < right:
                    remnant.append((hi, right, release))
            else:
                remnant.append((left, right, release))
        owners[r.space] = [*remnant, (lo, hi, r.release)]
    fences, temp_prices, events = [], dict(prices), []
    for e in graph.events:
        deps = list(e.prerequisites)
        for prior in sorted(follows.get(e.id, ())):
            id = f"{decision}.internal_reuse.{len(fences)}"
            fences.append(Event(id, "reuse", (prior,), (), decision, id))
            temp_prices[id] = Quantity(1, "cp0_tick", "model", "closed lease endpoint")
            deps.append(id)
        events.append(replace(e, prerequisites=tuple(deps)))
    temp = replace(graph, events=tuple(events + fences))
    ids = {e.id for e in graph.events}
    witness = {s.event_id: Interval(s.start, s.end)
               for s in replay(temp, {}, event_prices=temp_prices) if s.event_id in ids}
    return witness


def _assemble(graph, prices, witness, solved, transfers, placed, evictions, groups,
              decision, policy, grants, carry):
    graph = jr._bind_release_order(graph, placed, witness)
    result = replace(solved, witness=witness,
                     placement={b.name: b.fixed_address for b in jr._buffers(placed)})
    ready = jr._published_ready(groups)
    next_carry = tuple(jr.Resident(r.space, r.band, r.address, r.id,
                                  ready.get(r.id, r.ready), r.range)
                       for r in placed if r.retained)
    plan = jr.PlanResult(decision, policy.mode, graph, prices,
                         jr._bindings(transfers, placed, groups), result, transfers,
                         placed, evictions, groups, next_carry, jr._traffic(transfers), 0)
    hz.verify_plan(plan, grants, carry=carry)
    return plan


def seeded_decision(base, prices, requests, grants, *, entry, boundary, decision, known,
                    carry=(), policy=jr.Policy(), budget=jr.Budget(), shared_bus=True,
                    refine=True, audit=None, overlapping_consumers=False):
    """Use the ordinary request order. Return a verified candidate on solver timeout."""
    requests, carry, known = tuple(requests), tuple(carry), frozenset(known)
    catalog, incoming, fixed = jr._input(base, prices, requests, grants, entry, boundary,
                                        known, carry, policy, budget)
    control = jr._goals(policy, catalog, incoming, requests)
    first = next(control)
    frontier = (hz._neighborhood(policy, catalog, incoming, requests, budget)
                if policy.mode == "online" else (first,))
    choices = {frozenset(first): None}
    if refine:
        for keep in frontier:
            if len(choices) >= budget.max_candidates:
                break
            choices[frozenset(keep)] = None
    # For an online prefix which exceeds capacity, still try an ordinary
    # scratch-only construction, even when no optimization budget remains.
    fallback = frozenset()
    if policy.mode == "online" and fallback not in choices:
        choices[fallback] = None
    best, tried, unknown = None, 0, 0
    for keep in choices:
        started = monotonic()
        built = jr._build(base, prices, requests, entry, boundary, known, incoming, keep,
                          decision, shared_bus, policy.groups)
        if built is None:
            continue
        graph, service, allocations, transfers, evictions, groups = built
        graph = _ordered(graph, base, transfers,
                         overlapping_consumers=overlapping_consumers)
        seed = jr._assign(allocations, grants, incoming, fixed, 0, 1)
        if seed is None:
            continue
        witness = _serial_replay(graph, service, seed, decision)
        end = max(iv.end for iv in witness.values())
        serial = ScheduleResult("SERIAL_VERIFIED", witness, end, None, False)
        candidate = _assemble(graph, service, witness, serial, transfers, seed, evictions,
                              groups, decision, policy, grants, carry)
        initial = monotonic() - started
        status, seconds = "SKIPPED", 0.0
        if refine and tried < budget.max_candidates:
            buffers, domains, origins, cap = hz._domains(allocations, grants, incoming, fixed)
            # Freeze ordinary issue/join/fold timing. Reopen exact addresses and
            # keep masks, avoiding timing search across 112 serialized requests.
            hints = {r.id: r.address + origins[r.space] for r in seed}
            scratch = tuple(r.id for r in seed if r.space == "cart"
                            and not r.retained and not r.incoming)
            started = monotonic()
            optimized = hz._solve(
                graph, {}, event_prices=service, buffers=buffers, capacity=cap,
                address_domains=domains, fixed_starts={k: v.start for k, v in witness.items()},
                warm_start_placement=hints, minimize_address_high=scratch,
                time_limit_seconds=budget.seconds_per_candidate)
            seconds = monotonic() - started
            tried += 1
            status = optimized.status
            if optimized.witness is None:
                unknown += jr._unresolved(optimized)
            else:
                placed = tuple(hz._reservations(allocations, grants, incoming,
                                                optimized.placement, origins))
                candidate = _assemble(graph, service, optimized.witness, optimized, transfers,
                                      placed, evictions, groups, decision, policy, grants, carry)
        traffic = candidate.traffic
        observed = dict(policy.observed)
        score = (candidate.result.makespan, traffic.sd_bytes, traffic.pi_bytes,
                 -sum(observed.get(b, 0) for _, b in keep), -len(keep),
                 candidate.result.status == "SERIAL_VERIFIED")
        if best is None or score < best[0]:
            best = score, candidate
        if audit is not None:
            audit.append({"kept": len(keep), "seed_seconds": initial, "solve_seconds": seconds,
                          "solver": status, "makespan": end,
                          "address_changes": sum(a.address != b.address for a, b in
                                                 zip(seed, candidate.reservations)),
                          "scratch_high_before": max((r.address for r in seed if
                                                      r.space == "cart" and not r.retained and not r.incoming), default=0),
                          "scratch_high_after": max((r.address for r in candidate.reservations if
                                                     r.space == "cart" and not r.retained and not r.incoming), default=0)})
    if best is None:
        raise jr.SearchIncomplete("ordinary serial construction found no verified incumbent")
    return jr._finish_search(best, tried, unknown)

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
