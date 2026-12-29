"""CP-SAT scheduling of the non-interrupting subset of canonical Event IR.

Result bounds certify only this fixed-choice scheduling model. Interrupts and
preemptible work are rejected until their priority semantics can be encoded.
"""
from dataclasses import dataclass, replace
import math
from typing import Mapping

from ortools.sat.python import cp_model

from .event_ir import Graph, IncompleteGraphError
from .inventory import Quantity
from .spec import UnpricedService
from .verify_schedule import Interval, verify_schedule


@dataclass(frozen=True)
class ScheduleResult:
    status: str
    witness: Mapping[str, Interval] | None
    makespan: int | None
    objective_bound: float | None
    optimal: bool
    choices: Mapping[str, str] | None = None
    placement: Mapping[str, int] | None = None
    optimality_gap: float | None = None


def solve(graph: Graph, prices: Mapping[str, Quantity], *,
          choices: Mapping[str, str] | None = None,
          time_limit_seconds: float | None = None,
          buffers=None, capacity=None,
          event_prices: Mapping[str, Quantity] | None = None,
          memory_spaces=None,
          arbitrate_pi_sp_dma: bool = False,
          forbidden_icache_pairs=None,
          warm_start_witness: Mapping[str, Interval] | None = None,
          warm_start_placement: Mapping[str, int] | None = None,
          address_domains: Mapping[str, tuple[tuple[int, int], ...]] | None = None,
          fixed_starts: Mapping[str, int] | None = None,
          minimize_address_high: tuple[str, ...] = ()) -> ScheduleResult:
    """Optimize alternatives, optionally fixing a subset; reject ISR semantics.

    Absent events remain zero-duration dependency pass-throughs. The witness
    includes those events, so it is directly checkable against the projected IR.
    """
    if event_prices is not None:
        if prices:
            raise ValueError('provide service-ref or event-id prices, not both')
        # The verifier is service-keyed. Give each priced event its own key so
        # distinct catalog prices cannot accidentally collapse shared services.
        graph = replace(graph, events=tuple(replace(e, service_ref=e.id)
                        if e.service_ref is not None else e for e in graph.events))
        prices = event_prices
    if not graph.complete:
        raise IncompleteGraphError('partial graph: ' + ', '.join(graph.omissions))
    groups = {}
    for e in graph.events:
        if e.alt_group is not None:
            groups.setdefault(e.alt_group, set()).add(e.alt_choice)
    choices = {} if choices is None else dict(choices)
    if any(g not in groups or c not in groups[g] for g, c in choices.items()):
        raise ValueError('unknown alternative choice')
    possible = lambda e: e.alt_group is None or e.alt_group not in choices or choices[e.alt_group] == e.alt_choice
    if any(possible(e) and (e.kind == 'isr' or e.interruptible_at) for e in graph.events):
        raise ValueError('CP-SAT interrupt semantics not yet supported')
    lengths = {}
    for e in graph.events:
        if not possible(e) or e.service_ref is None:
            lengths[e.id] = 0
            continue
        price = prices.get(e.service_ref)
        if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
            raise UnpricedService(e.service_ref)
        lengths[e.id] = price.value
    if buffers is not None:
        from graphlib import TopologicalSorter
        from .placement import _joint_spaces
        if groups or any(b.movable for b in buffers):
            raise ValueError('joint placement requires fixed choices and resident buffers')
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in graph.events}).static_order())
        spaces, capacities = _joint_spaces(graph, order, buffers, capacity, memory_spaces)
    elif capacity is not None or memory_spaces is not None or forbidden_icache_pairs:
        raise ValueError('capacity, memory spaces and I-cache pairs require buffers')
    if address_domains is not None:
        if buffers is None or set(address_domains) != {b.name for b in buffers}:
            raise ValueError('address domains must cover every joint buffer')
        for b in buffers:
            ranges = address_domains[b.name]
            cap = capacities[spaces[b.name]]
            if not ranges or any(type(a) is not int or type(z) is not int
                                 or not 0 <= a <= z <= cap - b.size for a, z in ranges):
                raise ValueError('invalid address domain: ' + b.name)
    horizon = sum(lengths.values()) + (len(buffers) if buffers is not None else 0)
    model = cp_model.CpModel()
    literals = {}
    for group, options in groups.items():
        for option in sorted(options):
            literals[group, option] = model.new_bool_var(f'choice:{group}:{option}')
        model.add_exactly_one(literals[group, option] for option in options)
        if group in choices:
            model.add(literals[group, choices[group]] == 1)
    def present(e):
        return 1 if e.alt_group is None else literals[e.alt_group, e.alt_choice]
    events = {e.id: e for e in graph.events}
    accesses = {}
    for event in graph.events:
        for key in set(event.reads + event.writes):
            accesses.setdefault(key, []).append(event)
    for lease in graph.leases:
        model.add(present(events[lease.acquire]) == present(events[lease.release]))
        key = f'{lease.region}@{lease.generation}'
        for event in accesses.get(key, ()):
            model.add(present(event) <= present(events[lease.acquire]))
    fixed_starts = {} if fixed_starts is None else fixed_starts
    if (fixed_starts.keys() - events.keys() or any(
            type(t) is not int or not 0 <= t <= horizon for t in fixed_starts.values())):
        raise ValueError('invalid fixed event start')
    starts, ends, claims = {}, {}, {}
    for e in graph.events:
        lo = fixed_starts.get(e.id, 0)
        hi = fixed_starts.get(e.id, horizon)
        starts[e.id] = model.new_int_var(lo, hi, f'start:{e.id}')
        ends[e.id] = model.new_int_var(0, horizon, f'end:{e.id}')
        if e.alt_group is None:
            interval = model.new_interval_var(starts[e.id], lengths[e.id], ends[e.id], f'event:{e.id}')
        else:
            literal = present(e)
            interval = model.new_optional_interval_var(starts[e.id], lengths[e.id], ends[e.id], literal, f'event:{e.id}')
            model.add(ends[e.id] == starts[e.id]).only_enforce_if(literal.Not())
        if lengths[e.id]:
            for resource in e.resources:
                claims.setdefault(resource, []).append(interval)
            if arbitrate_pi_sp_dma and any(r in e.resources for r in ('pi', 'sp_dma')):
                claims.setdefault('dma_bus', []).append(interval)
    for e in graph.events:
        for dep in e.prerequisites:
            model.add(starts[e.id] >= ends[dep])
    for intervals in claims.values():
        model.add_no_overlap(intervals)
    addresses = {}
    if buffers is not None:
        rectangles, storage = {}, {}
        for i, b in enumerate(buffers):
            space = spaces[b.name]
            cap = capacities[space]
            if address_domains is None:
                address = model.new_int_var(0, cap, f'address:{i}')
            else:
                domain = cp_model.Domain.from_intervals(address_domains[b.name])
                address = model.new_int_var_from_domain(domain, f'address:{i}')
            q = model.new_int_var(0, cap // b.align, f'alignment:{i}')
            model.add(address == q * b.align)
            model.add(address + b.size <= cap)
            if b.fixed_address is not None:
                model.add(address == b.fixed_address)
            if b.storage in storage:
                model.add(address == storage[b.storage])
            elif b.storage is not None:
                storage[b.storage] = address
            duration = model.new_int_var(1, horizon + 1, f'lifetime:{i}')
            end = model.new_int_var(1, horizon + 1, f'life-end:{i}')
            model.add(end == ends[b.last_use] + 1)
            model.add(duration == end - starts[b.birth])
            xs, ys = rectangles.setdefault(space, ([], []))
            xs.append(model.new_fixed_size_interval_var(address, b.size, f'addr-interval:{i}'))
            ys.append(model.new_interval_var(starts[b.birth], duration, end, f'life-interval:{i}'))
            addresses[b.name] = address
        for xs, ys in rectangles.values():
            model.add_no_overlap_2d(xs, ys)
    makespan = model.new_int_var(0, horizon, 'makespan')
    if ends:
        model.add_max_equality(makespan, list(ends.values()))
    else:
        model.add(makespan == 0)
    if minimize_address_high:
        if (fixed_starts.keys() != events.keys() or choices.keys() != groups.keys()
                or set(minimize_address_high) - addresses.keys()):
            raise ValueError('address-only objective requires a fixed schedule and named buffers')
        high = model.new_int_var(0, max(capacities.values()), 'address-high')
        model.add_max_equality(high, [addresses[name] for name in minimize_address_high])
        model.minimize(high)
    else:
        model.minimize(makespan)
    if warm_start_witness is not None:
        for eid, iv in warm_start_witness.items():
            if eid in starts:
                model.add_hint(starts[eid], iv.start)
    if warm_start_placement is not None and buffers is not None:
        for bname, addr in warm_start_placement.items():
            if bname in addresses:
                model.add_hint(addresses[bname], addr)
    solver = cp_model.CpSolver()
    if address_domains is not None:
        solver.parameters.num_search_workers = 1
    if time_limit_seconds is not None:
        if isinstance(time_limit_seconds, bool) or not isinstance(time_limit_seconds, (int, float)) or not 0 < time_limit_seconds < float('inf'):
            raise ValueError('time limit must be finite and positive')
        solver.parameters.max_time_in_seconds = time_limit_seconds
    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ScheduleResult(name, None, None, None, False)
    picked = {g: next(c for c in opts if solver.boolean_value(literals[g, c]))
              for g, opts in groups.items()}
    selected = project_fixed_choices(graph, picked)
    witness = {e.id: Interval(solver.value(starts[e.id]), solver.value(ends[e.id]))
               for e in graph.events}
    if arbitrate_pi_sp_dma:
        selected = replace(selected, events=tuple(
            replace(e, resources=e.resources + ('dma_bus',))
            if any(r in e.resources for r in ('pi', 'sp_dma')) else e
            for e in selected.events
        ))
    value = verify_schedule(selected, prices, witness)
    placement = {k: solver.value(v) for k, v in addresses.items()} if buffers is not None else None
    if buffers is not None:
        from .placement import verify_joint_placement
        verify_joint_placement(graph, prices, witness, buffers, capacity, placement,
                               memory_spaces=memory_spaces,
                               forbidden_icache_pairs=forbidden_icache_pairs)
    # With every start and alternative fixed, the makespan is known. The
    # solver's own bound is an address in this mode, not a timing estimate.
    best_bound = value if minimize_address_high else solver.best_objective_bound
    is_optimal = (status == cp_model.OPTIMAL)
    if is_optimal:
        gap = 0.0
    elif status == cp_model.FEASIBLE and best_bound is not None and value:
        gap = max(0.0, (value - best_bound) / float(value))
    else:
        gap = None
    return ScheduleResult(name, witness, value, best_bound,
                          is_optimal, picked, placement, optimality_gap=gap)


def project_fixed_choices(graph: Graph, choices: Mapping[str, str] | None = None) -> Graph:
    """Materialize explicit choices as an equivalent fixed canonical graph."""
    groups = {}
    for e in graph.events:
        if e.alt_group is not None:
            groups.setdefault(e.alt_group, set()).add(e.alt_choice)
    choices = {} if choices is None else dict(choices)
    if set(choices) != set(groups) or any(choices[g] not in opts for g, opts in groups.items()):
        raise ValueError('missing or unknown alternative choice')
    present = {e.id for e in graph.events if e.alt_group is None or choices[e.alt_group] == e.alt_choice}
    graph.validate_presence(present)
    # Access and lease structure is kept as validated in the original graph.
    events = tuple(replace(e, resources=(), service_ref=None, size=None,
                           kind='op', triggered_by=None, interruptible_at=(), priority=0,
                           alt_group=None, alt_choice=None)
                   if e.id not in present else replace(e, alt_group=None, alt_choice=None)
                   for e in graph.events)
    return Graph(events, graph.leases, graph.complete, graph.omissions)


@dataclass(frozen=True)
class Candidate:
    """One explicit, equivalently priced workload for the existing solver.

    work_id is the caller's work-equivalence contract, not a numerical proof.
    Structural choices such as ring depth, chunks and resident tensors must
    already be represented by this graph and its physical buffer geometry.
    """
    name: str
    graph: Graph
    event_prices: Mapping[str, Quantity]
    buffers: tuple
    capacity: int | dict
    work_id: str
    memory_spaces: Mapping[str, str] | None = None


def replay_solution(graph, event_prices, result, *, buffers, capacity, memory_spaces=None):
    """Replay the solver's resource order and independently check its placement.

    Native Tick arbitration is a different schedule. This bridge freezes each
    positive-duration unary resource order, then preserves the solver's closed
    memory-lifetime convention with explicit one-tick alias-reuse gaps. These
    gaps are modelling constraints, never measured cache or DMA service costs.
    The returned spans contain only original events.
    """
    from .event_ir import Event
    from .placement import verify_joint_placement
    from .replay import replay

    if result.witness is None or result.placement is None:
        raise ValueError('a feasible schedule with checked placement is required')
    buffers = tuple(buffers)
    verify_joint_placement(graph, {}, result.witness, buffers, capacity, result.placement,
                           event_prices=event_prices, memory_spaces=memory_spaces)
    deps = {e.id: set(e.prerequisites) for e in graph.events}
    resources = {}
    for event in graph.events:
        interval = result.witness[event.id]
        if interval.end > interval.start:
            for resource in event.resources:
                resources.setdefault(resource, []).append((interval.start, interval.end, event.id))
    for claims in resources.values():
        claims.sort()
        for previous, current in zip(claims, claims[1:]):
            deps[current[2]].add(previous[2])
    spaces = ({b.name: 'rdram' for b in buffers} if memory_spaces is None else memory_spaces)
    gaps = {}
    for i, a in enumerate(buffers):
        x = result.placement[a.name]
        for b in buffers[:i]:
            y = result.placement[b.name]
            if spaces[a.name] != spaces[b.name] or x >= y + b.size or y >= x + a.size:
                continue
            first, second = ((a, b) if result.witness[a.last_use].end < result.witness[b.birth].start
                             else (b, a))
            pair = (first.last_use, second.birth)
            if pair not in gaps:
                name = f'__cpsat_replay_gap_{len(gaps)}'
                if name in deps:
                    raise ValueError('reserved replay-gap event name')
                gaps[pair] = name
            deps[second.birth].add(gaps[pair])
    events = [replace(e, prerequisites=tuple(sorted(deps[e.id]))) for e in graph.events]
    prices = dict(event_prices)
    for (release, acquire), name in gaps.items():
        events.append(Event(name, 'placement_tick_gap', (release,), (),
                            'cpsat.py:closed_placement_lifetime', service_ref=name))
        prices[name] = Quantity(1, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION',
                                'closed placement lifetime requires strict release before reuse')
    ordered = Graph(tuple(events), graph.leases, graph.complete, graph.omissions)
    spans = tuple(span for span in replay(ordered, {}, event_prices=prices)
                  if span.event_id in deps)
    witness = {span.event_id: Interval(span.start, span.end) for span in spans}
    verify_joint_placement(graph, {}, witness, buffers, capacity, result.placement,
                           event_prices=event_prices, memory_spaces=memory_spaces)
    return spans


def compare_candidates(candidates, *, baseline_name, ticks_per_ms=46875,
                       time_limit_seconds=10.0):
    """Search an explicit candidate set using existing CP-SAT, Tick and placement.

    Pareto membership concerns chosen-order Tick replays and static reservation
    bytes within this input set only. Solver optimality certifies each fixed
    graph, never hardware timing or completeness of the candidate family.
    Native Tick is reported separately and may violate solver-selected aliases.
    """
    from .placement import reserved_bytes, verify_joint_placement
    from .replay import replay

    candidates = tuple(candidates)
    if (not candidates or any(not isinstance(c, Candidate) for c in candidates)
            or any(not isinstance(c.name, str) or not c.name.strip() for c in candidates)
            or len({c.name for c in candidates}) != len(candidates)
            or baseline_name not in {c.name for c in candidates}):
        raise ValueError('unique named candidates and an included baseline are required')
    if (any(not isinstance(c.work_id, str) or not c.work_id.strip() for c in candidates)
            or len({c.work_id for c in candidates}) != 1):
        raise ValueError('candidates require the same explicit work-equivalence contract')
    if isinstance(ticks_per_ms, bool) or not isinstance(ticks_per_ms, (int, float)) or not 0 < ticks_per_ms < float('inf'):
        raise ValueError('ticks_per_ms must be finite and positive')
    reports = []
    for candidate in candidates:
        reservations = reserved_bytes(candidate.buffers, memory_spaces=candidate.memory_spaces)
        result = solve(candidate.graph, {}, event_prices=candidate.event_prices,
                       buffers=candidate.buffers, capacity=candidate.capacity,
                       memory_spaces=candidate.memory_spaces, time_limit_seconds=time_limit_seconds)
        row = dict(name=candidate.name, work_id=candidate.work_id,
                   evidence='SIM-UNVALIDATED', status=result.status,
                   reservation_bytes=reservations, rdram_reserved_bytes=reservations.get('rdram', 0),
                   cpsat_makespan_ticks=result.makespan, cpsat_bound_ticks=result.objective_bound,
                   cpsat_optimal=result.optimal, pareto=False,
                   scope='explicit candidate family; fixed graph costs and unary resources')
        if result.witness is not None:
            native = replay(candidate.graph, {}, event_prices=candidate.event_prices)
            native_witness = {s.event_id: Interval(s.start, s.end) for s in native}
            try:
                verify_joint_placement(candidate.graph, {}, native_witness, candidate.buffers,
                                       candidate.capacity, result.placement,
                                       event_prices=candidate.event_prices,
                                       memory_spaces=candidate.memory_spaces)
                native_error = None
            except ValueError as error:
                native_error = str(error)
            spans = replay_solution(candidate.graph, candidate.event_prices, result,
                                    buffers=candidate.buffers, capacity=candidate.capacity,
                                    memory_spaces=candidate.memory_spaces)
            end = max((s.end for s in spans), default=0)
            busy = {}
            for span in spans:
                for resource in span.resources:
                    busy[resource] = busy.get(resource, 0) + span.end - span.start
            spaces = ({b.name: 'rdram' for b in candidate.buffers}
                      if candidate.memory_spaces is None else candidate.memory_spaces)
            extents = {}
            for buffer in candidate.buffers:
                space = spaces[buffer.name]
                extents[space] = max(extents.get(space, 0), result.placement[buffer.name] + buffer.size)
            row.update(native_tick_makespan_ticks=max((s.end for s in native), default=0),
                       native_tick_placement_valid=native_error is None,
                       native_tick_placement_error=native_error,
                       tick_makespan_ticks=end, tick_ms=end / ticks_per_ms,
                       tick_busy_ticks=busy,
                       tick_utilization={r: n / end if end else 0.0 for r, n in busy.items()},
                       placement_extent_bytes=extents,
                       tick_gap_to_cpsat_bound_ticks=end-result.objective_bound)
        reports.append(row)
    baseline = next(r for r in reports if r['name'] == baseline_name)
    family_solved = all(r['status'] in ('OPTIMAL', 'INFEASIBLE') for r in reports)
    for row in reports:
        row['candidate_family_solved'] = family_solved
        row['frontier_scope'] = 'feasible chosen-order replays in the explicit candidate set'
        freed = baseline['rdram_reserved_bytes'] - row['rdram_reserved_bytes']
        delta = (row['tick_ms'] - baseline['tick_ms']
                 if 'tick_ms' in row and 'tick_ms' in baseline else None)
        row.update(rdram_freed_bytes=freed, delta_ms=delta,
                   ms_per_MiB_freed=delta * (1 << 20) / freed if delta is not None and freed > 0 else None)
        if 'tick_makespan_ticks' in row:
            row['pareto'] = not any(
                other is not row and 'tick_makespan_ticks' in other
                and other['rdram_reserved_bytes'] <= row['rdram_reserved_bytes']
                and other['tick_makespan_ticks'] <= row['tick_makespan_ticks']
                and (other['rdram_reserved_bytes'] < row['rdram_reserved_bytes']
                     or other['tick_makespan_ticks'] < row['tick_makespan_ticks'])
                for other in reports)
    return reports


class FalseProofError(ValueError):
    """Raised when an independent verifier detects a false optimality or feasibility claim."""
    pass


def compute_critical_path(graph: Graph, prices: Mapping[str, Quantity]) -> int:
    """Compute the fixed-choice graph's priced precedence lower bound."""
    from graphlib import TopologicalSorter
    if any(e.alt_group is not None for e in graph.events):
        raise ValueError('critical path requires fixed alternative choices')
    bound_prices = graph.bind_services(prices)
    events = {e.id: e for e in graph.events}
    order = TopologicalSorter({e.id: e.prerequisites for e in graph.events}).static_order()
    earliest_end = {}
    for event_id in order:
        e = events[event_id]
        pred_end = max((earliest_end[p] for p in e.prerequisites), default=0)
        earliest_end[event_id] = pred_end + (bound_prices[event_id].value if e.service_ref else 0)
    return max(earliest_end.values(), default=0)


def verify_certified_schedule_and_placement(
    graph: Graph, prices: Mapping[str, Quantity], witness: Mapping[str, Interval],
    buffers=None, capacity=None, placement=None, *,
    claimed_makespan: int | None = None,
    claimed_bound: float | None = None,
    claimed_gap: float | None = None,
    claimed_optimal: bool = False,
    memory_spaces=None,
    arbitrate_pi_sp_dma: bool = False,
    forbidden_icache_pairs=None
) -> int:
    """Verify a modeled schedule and placement and check reported bound consistency.

    The bound and gap checks detect internal contradictions; they do not prove
    the solver's lower bound independently or establish global optimality.
    """
    if witness is None:
        raise FalseProofError("Missing schedule witness")
    if not graph.complete:
        raise FalseProofError('Cannot certify an incomplete graph')
    if buffers is None and (capacity is not None or placement is not None
                            or memory_spaces is not None or forbidden_icache_pairs):
        raise FalseProofError('Placement constraints require buffers')

    # A certificate must cover every event with its bound service duration,
    # even when there is no placement request to validate the schedule for us.
    try:
        verify_schedule(graph, prices, witness)
    except (ValueError, UnpricedService) as err:
        raise FalseProofError(f"Invalid schedule witness: {err}") from err
    
    # 1. Verify precedence
    for e in graph.events:
        if e.id not in witness:
            continue
        e_span = witness[e.id]
        for p in e.prerequisites:
            if p in witness and witness[p].end > e_span.start:
                raise FalseProofError(
                    f"Historical false-proof: precedence violation ({p} end={witness[p].end} > {e.id} start={e_span.start})"
                )
    
    # 2. Verify unary resource non-overlap
    res_spans: dict[str, list[Interval]] = {}
    for e in graph.events:
        if e.id not in witness:
            continue
        span = witness[e.id]
        if span.end <= span.start:
            continue
        for r in e.resources:
            res_spans.setdefault(r, []).append(span)
        if arbitrate_pi_sp_dma and any(r in e.resources for r in ('pi', 'sp_dma')):
            res_spans.setdefault('dma_bus', []).append(span)
    
    for r, intervals in res_spans.items():
        sorted_intervals = sorted(intervals, key=lambda iv: (iv.start, iv.end))
        for i in range(len(sorted_intervals) - 1):
            if sorted_intervals[i].end > sorted_intervals[i+1].start:
                raise FalseProofError(
                    f"Historical false-proof: resource conflict on '{r}' "
                    f"[{sorted_intervals[i].start}, {sorted_intervals[i].end}] overlaps "
                    f"[{sorted_intervals[i+1].start}, {sorted_intervals[i+1].end}]"
                )
    
    # 3. Verify placement if buffers provided
    if buffers is not None:
        if placement is None:
            raise FalseProofError("Missing placement for buffers")
        from .placement import verify_joint_placement
        try:
            verify_joint_placement(graph, prices, witness, buffers, capacity, placement,
                                   memory_spaces=memory_spaces,
                                   forbidden_icache_pairs=forbidden_icache_pairs)
        except ValueError as err:
            raise FalseProofError(f"Historical false-proof in placement: {err}") from err

    actual_makespan = max((iv.end for iv in witness.values()), default=0)
    if claimed_makespan is not None and (type(claimed_makespan) is not int or claimed_makespan < 0):
        raise FalseProofError('Invalid claimed makespan')
    if claimed_makespan is not None and claimed_makespan != actual_makespan:
        raise FalseProofError(f"Claimed makespan {claimed_makespan} != actual makespan {actual_makespan}")
    
    # 4. Check the reported bound and gap for internal consistency only.
    if type(claimed_optimal) is not bool:
        raise FalseProofError('Invalid optimality flag')
    for name, value in (('bound', claimed_bound), ('gap', claimed_gap)):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise FalseProofError(f'Invalid claimed {name}')
    if claimed_bound is None and (claimed_gap is not None or claimed_optimal):
        raise FalseProofError('Gap or optimality claim requires a bound')
    if claimed_gap is not None and claimed_gap > 1:
        raise FalseProofError('Invalid claimed gap')
    if claimed_bound is not None:
        if claimed_bound < 0:
            raise FalseProofError(f"Historical false-proof: negative bound {claimed_bound}")
        if claimed_bound > actual_makespan:
            raise FalseProofError(
                f"Historical false-proof: claimed bound {claimed_bound} exceeds verified makespan {actual_makespan}"
            )
        if claimed_optimal:
            if claimed_bound < actual_makespan:
                raise FalseProofError(
                    f"Historical false-proof: claimed OPTIMAL but bound {claimed_bound} < makespan {actual_makespan}"
                )
            if claimed_gap is not None and claimed_gap > 1e-6:
                raise FalseProofError(
                    f"Historical false-proof: claimed OPTIMAL with non-zero gap {claimed_gap}"
                )
        if claimed_gap is not None and actual_makespan > 0:
            expected_gap = max(0.0, (actual_makespan - claimed_bound) / float(actual_makespan))
            if abs(claimed_gap - expected_gap) > 1e-4:
                raise FalseProofError(
                    f"Historical false-proof: claimed gap {claimed_gap} contradicts bound {claimed_bound} "
                    f"and makespan {actual_makespan} (expected {expected_gap})"
                )
        if claimed_gap is not None and actual_makespan == 0 and claimed_gap != 0:
            raise FalseProofError('Nonzero gap for zero makespan')
    return actual_makespan


def solve_decomposed_g3(
    graph: Graph, prices: Mapping[str, Quantity], buffers, capacities, *,
    memory_spaces=None, time_limit_seconds: float | None = 10.0,
    arbitrate_pi_sp_dma: bool = False, forbidden_icache_pairs=None
) -> ScheduleResult:
    """Solve joint G3 token schedule + placement via decomposition and replay warm starts.
    The static hint has a separate 250ms solver budget; time_limit_seconds
    applies to the joint solver. Both runs exclude model construction.
    The verifier checks the schedule, placement, and bound consistency; the
    CP-SAT lower bound itself remains solver-reported.
    """
    from graphlib import TopologicalSorter
    from .replay import replay
    from .placement import StaticPlacementUnavailable, _joint_spaces, solve as placement_solve

    # Replay and joint solve consume the same service-keyed price table.
    spans = replay(graph, prices)
    warm_witness = {s.event_id: Interval(s.start, s.end) for s in spans}
    order = tuple(TopologicalSorter({e.id: e.prerequisites for e in graph.events}).static_order())
    spaces, physical_caps = _joint_spaces(graph, order, buffers, capacities, memory_spaces)
    warm_placement = {b.name: b.fixed_address for b in buffers if b.fixed_address is not None}

    # A static packing is only a hint. An arbitrary topological order may
    # overlap lifetimes that the timed solver can legally serialize.
    rdram_buffers = [b for b in buffers if spaces[b.name] == 'rdram']
    other_names = {b.name for b in buffers if spaces[b.name] != 'rdram'}
    if rdram_buffers and not any(f'{lease.region}@{lease.generation}' in other_names
                                 for lease in graph.leases):
        try:
            static = placement_solve(graph, order, rdram_buffers, physical_caps['rdram'],
                                     time_limit_seconds=0.25)
        except StaticPlacementUnavailable:
            pass
        else:
            warm_placement.update((name, addr) for name, addr in static.items()
                                  if addr is not None)

    # Step 2: Full joint CP-SAT model warm-started with decomposition solution
    res = solve(
        graph, prices, buffers=buffers, capacity=capacities,
        memory_spaces=memory_spaces, time_limit_seconds=time_limit_seconds,
        arbitrate_pi_sp_dma=arbitrate_pi_sp_dma,
        forbidden_icache_pairs=forbidden_icache_pairs,
        warm_start_witness=warm_witness,
        warm_start_placement=warm_placement
    )
    
    def verify_result(result: ScheduleResult) -> None:
        verify_certified_schedule_and_placement(
            graph, prices, result.witness, buffers=buffers, capacity=capacities,
            placement=result.placement, claimed_makespan=result.makespan,
            claimed_bound=result.objective_bound, claimed_gap=result.optimality_gap,
            claimed_optimal=result.optimal, memory_spaces=memory_spaces,
            arbitrate_pi_sp_dma=arbitrate_pi_sp_dma,
            forbidden_icache_pairs=forbidden_icache_pairs
        )

    if res.status in ('OPTIMAL', 'FEASIBLE'):
        verify_result(res)
        return res
    if res.status != 'UNKNOWN':
        return res

    # A topological placement can alias buffers that are live concurrently
    # under replay. Only publish the fallback when the timed verifier accepts it.
    actual_makespan = max((iv.end for iv in warm_witness.values()), default=0)
    cp_bound = compute_critical_path(graph, prices)
    gap = (actual_makespan - cp_bound) / actual_makespan if actual_makespan else 0.0
    fallback = ScheduleResult('FEASIBLE', warm_witness, actual_makespan, cp_bound,
                              False, {}, warm_placement, optimality_gap=gap)
    try:
        verify_result(fallback)
    except FalseProofError:
        return res
    return fallback
