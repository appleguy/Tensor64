"""CP-SAT scheduling of the non-interrupting subset of canonical Event IR.

Result bounds certify only this fixed-choice scheduling model. Interrupts and
preemptible work are rejected until their priority semantics can be encoded.
"""
from dataclasses import dataclass, replace
from typing import Mapping

from ortools.sat.python import cp_model

from .event_ir import Graph
from .inventory import Quantity
from .verify_schedule import Interval, verify_schedule


@dataclass(frozen=True)
class ScheduleResult:
    status: str
    witness: Mapping[str, Interval] | None
    makespan: int | None
    objective_bound: float | None
    optimal: bool


def solve(graph: Graph, prices: Mapping[str, Quantity], *,
          choices: Mapping[str, str] | None = None,
          time_limit_seconds: float | None = None) -> ScheduleResult:
    """Optimize a fixed alternative selection, failing closed on ISR semantics.

    Absent events remain zero-duration dependency pass-throughs. The witness
    includes those events, so it is directly checkable against the projected IR.
    """
    selected = project_fixed_choices(graph, choices)
    if any(e.kind == 'isr' or e.interruptible_at for e in selected.events):
        raise ValueError('CP-SAT interrupt semantics not yet supported')
    durations = selected.bind_services(prices)
    lengths = {e.id: durations[e.id].value if e.service_ref else 0 for e in selected.events}
    horizon = sum(lengths.values())
    model = cp_model.CpModel()
    starts, ends, claims = {}, {}, {}
    for e in selected.events:
        starts[e.id] = model.new_int_var(0, horizon, f'start:{e.id}')
        ends[e.id] = model.new_int_var(0, horizon, f'end:{e.id}')
        interval = model.new_interval_var(starts[e.id], lengths[e.id], ends[e.id], f'event:{e.id}')
        if lengths[e.id]:
            for resource in e.resources:
                claims.setdefault(resource, []).append(interval)
    for e in selected.events:
        for dep in e.prerequisites:
            model.add(starts[e.id] >= ends[dep])
    for intervals in claims.values():
        model.add_no_overlap(intervals)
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
    witness = {e.id: Interval(solver.value(starts[e.id]), solver.value(ends[e.id]))
               for e in selected.events}
    value = verify_schedule(selected, prices, witness)
    return ScheduleResult(name, witness, value, solver.best_objective_bound,
                          status == cp_model.OPTIMAL)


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
