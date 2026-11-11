"""CP-SAT scheduling of the non-interrupting subset of canonical Event IR.

Result bounds certify only this fixed-choice scheduling model. Interrupts and
preemptible work are rejected until their priority semantics can be encoded.
"""
from dataclasses import dataclass, replace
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


def solve(graph: Graph, prices: Mapping[str, Quantity], *,
          choices: Mapping[str, str] | None = None,
          time_limit_seconds: float | None = None,
          buffers=None, capacity=None,
          event_prices: Mapping[str, Quantity] | None = None,
          memory_spaces=None) -> ScheduleResult:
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
    elif capacity is not None or memory_spaces is not None:
        raise ValueError('capacity and memory spaces require buffers')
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
    for lease in graph.leases:
        model.add(present(events[lease.acquire]) == present(events[lease.release]))
    starts, ends, claims = {}, {}, {}
    for e in graph.events:
        starts[e.id] = model.new_int_var(0, horizon, f'start:{e.id}')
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
            address = model.new_int_var(0, cap, f'address:{i}')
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
    model.minimize(makespan)
    solver = cp_model.CpSolver()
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
    value = verify_schedule(selected, prices, witness)
    placement = {k: solver.value(v) for k, v in addresses.items()} if buffers is not None else None
    if buffers is not None:
        from .placement import verify_joint_placement
        verify_joint_placement(graph, prices, witness, buffers, capacity, placement, memory_spaces=memory_spaces)
    return ScheduleResult(name, witness, value, solver.best_objective_bound,
                          status == cp_model.OPTIMAL, picked, placement)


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
    if any((lease.acquire in present) != (lease.release in present) for lease in graph.leases):
        raise ValueError('alternative leaves an unclosed lease')
    # Access and lease structure is kept as validated in the original graph.
    events = tuple(replace(e, resources=(), service_ref=None, size=None,
                           kind='op', triggered_by=None, interruptible_at=(), priority=0,
                           alt_group=None, alt_choice=None)
                   if e.id not in present else replace(e, alt_group=None, alt_choice=None)
                   for e in graph.events)
    return Graph(events, graph.leases, graph.complete, graph.omissions)
