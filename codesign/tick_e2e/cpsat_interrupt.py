"""Exact single-interrupt CP-SAT formulation over a fixed Event IR choice.

Supports at most one interruptible main-line operation and one ISR. Larger
interrupt sets fail closed rather than relaxing interrupt priority.
"""
from dataclasses import dataclass, replace
from typing import Mapping

from ortools.sat.python import cp_model

from .cpsat import project_fixed_choices
from .event_ir import Graph
from .inventory import Quantity
from .verify_interrupts import verify_interrupt_schedule
from .verify_schedule import Interval


@dataclass(frozen=True)
class InterruptResult:
    status: str
    witness: Mapping[str, tuple[Interval, ...]] | None
    makespan: int | None
    objective_bound: float | None
    optimal: bool
    wait_reasons: Mapping[str, str] | None


def solve_interrupts(graph: Graph, prices: Mapping[str, Quantity], *,
                     choices: Mapping[str, str] | None = None,
                     time_limit_seconds: float | None = None,
                     event_prices: Mapping[str, Quantity] | None = None) -> InterruptResult:
    """Solve fixed-choice schedules with exact mid-operation ISR preemption.

    The bound covers this fixed graph only, not unselected alternatives. A
    witness contains zero-time pass-through nodes for absent alternatives.
    """
    if event_prices is not None:
        if prices:
            raise ValueError('provide service-ref or event-id prices, not both')
        graph = replace(graph, events=tuple(replace(e, service_ref=e.id)
                        if e.service_ref is not None else e for e in graph.events))
        prices = event_prices
    graph = project_fixed_choices(graph, choices)
    isrs = [e for e in graph.events if e.kind == 'isr']
    preemptible = [e for e in graph.events if e.interruptible_at]
    if len(isrs) != 1 or len(preemptible) > 1:
        raise ValueError('single ISR and at most one interruptible operation required')
    irq = isrs[0]
    events = {e.id: e for e in graph.events}
    if events[irq.triggered_by].service_ref is None:
        raise ValueError('ISR trigger must be a present priced operation')
    bound = graph.bind_services(prices)
    durations = {e.id: bound[e.id].value if e.service_ref else 0 for e in graph.events}
    if not durations[irq.id]:
        raise ValueError('zero duration ISR not supported')
    horizon = sum(durations.values())
    m = cp_model.CpModel()
    starts = {e.id: m.new_int_var(0, horizon, f'start:{e.id}') for e in graph.events}
    ends = {e.id: m.new_int_var(0, horizon, f'end:{e.id}') for e in graph.events}
    claims = {}
    def claim(resource, interval):
        claims.setdefault(resource, []).append(interval)
    op = preemptible[0] if preemptible else None
    splitvars = None
    for e in graph.events:
        duration = durations[e.id]
        if op is not None and e.id == op.id:
            # Exactly one of entirely before, preempted, entirely after ISR.
            before, split, after = (m.new_bool_var(f'{e.id}:{x}') for x in ('before', 'split', 'after'))
            m.add_exactly_one(before, split, after)
            n1 = m.new_int_var(0, duration, 'first duration')
            n2 = m.new_int_var(0, duration, 'second duration')
            s2 = m.new_int_var(0, horizon, 'second start')
            e1 = m.new_int_var(0, horizon, 'first end')
            m.add(n1 + n2 == duration)
            m.add(n1 == duration).only_enforce_if(before)
            m.add(n2 == duration).only_enforce_if(after)
            m.add(n1 >= 1).only_enforce_if(split)
            m.add(n2 >= 1).only_enforce_if(split)
            m.add(e1 == starts[irq.id]).only_enforce_if(split)
            m.add(s2 == ends[irq.id]).only_enforce_if(split)
            m.add(s2 == e1).only_enforce_if(before)
            m.add(e1 == starts[e.id]).only_enforce_if(after)
            m.add(s2 == starts[e.id]).only_enforce_if(after)
            first = m.new_interval_var(starts[e.id], n1, e1, 'first segment')
            second = m.new_interval_var(s2, n2, ends[e.id], 'second segment')
            claim('cpu', first); claim('cpu', second)
            splitvars = (n1, e1, s2)
        else:
            interval = m.new_interval_var(starts[e.id], duration, ends[e.id], f'event:{e.id}')
            if duration:
                for resource in e.resources:
                    claim(resource, interval)
    for e in graph.events:
        for dep in e.prerequisites:
            m.add(starts[e.id] >= ends[dep])
            if e.id != irq.id and dep == irq.triggered_by:
                m.add(starts[e.id] >= ends[irq.id])
    arrival = ends[irq.triggered_by]
    blockers = []
    for e in graph.events:
        if e.id == irq.id or (op is not None and e.id == op.id) or 'cpu' not in e.resources or not durations[e.id]:
            continue
        # Reify start < arrival < end; only such an atomic operation may
        # delay ISR service. CPU exclusivity implies at most one blocker.
        earlier = m.new_bool_var(f'{e.id}:started')
        later = m.new_bool_var(f'{e.id}:unfinished')
        blocking = m.new_bool_var(f'{e.id}:blocks')
        m.add(starts[e.id] < arrival).only_enforce_if(earlier)
        m.add(starts[e.id] >= arrival).only_enforce_if(earlier.Not())
        m.add(ends[e.id] > arrival).only_enforce_if(later)
        m.add(ends[e.id] <= arrival).only_enforce_if(later.Not())
        m.add_bool_and([earlier, later]).only_enforce_if(blocking)
        m.add_bool_or([earlier.Not(), later.Not()]).only_enforce_if(blocking.Not())
        m.add(starts[irq.id] == ends[e.id]).only_enforce_if(blocking)
        blockers.append(blocking)
    if blockers:
        blocked = m.new_bool_var('blocked')
        m.add_max_equality(blocked, blockers)
        m.add(starts[irq.id] == arrival).only_enforce_if(blocked.Not())
    else:
        m.add(starts[irq.id] == arrival)
    for intervals in claims.values():
        m.add_no_overlap(intervals)
    makespan = m.new_int_var(0, horizon, 'makespan')
    m.add_max_equality(makespan, list(ends.values()))
    m.minimize(makespan)
    solver = cp_model.CpSolver()
    if time_limit_seconds is not None:
        if isinstance(time_limit_seconds, bool) or not isinstance(time_limit_seconds, (int, float)) or not 0 < time_limit_seconds < float('inf'):
            raise ValueError('time limit must be finite and positive')
        solver.parameters.max_time_in_seconds = time_limit_seconds
    status = solver.solve(m)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return InterruptResult(name, None, None, None, False, None)
    witness = {e.id: (Interval(solver.value(starts[e.id]), solver.value(ends[e.id])),)
               for e in graph.events}
    if op is not None:
        n1, e1, s2 = splitvars
        start, end = solver.value(starts[op.id]), solver.value(ends[op.id])
        first_end, second_start = solver.value(e1), solver.value(s2)
        if 0 < solver.value(n1) < durations[op.id]:
            witness[op.id] = (Interval(start, first_end), Interval(second_start, end))
    value = verify_interrupt_schedule(graph, prices, witness)
    wait = {irq.id: 'isr_blocked_by_atomic'} if solver.value(starts[irq.id]) > solver.value(arrival) else {}
    return InterruptResult(name, witness, value, solver.best_objective_bound,
                           status == cp_model.OPTIMAL, wait)
