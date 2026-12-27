"""Optimize and replay a Tick resource DAG with integer service times.

The result is conditional on the supplied DAG, capacities and durations; it
is not a physical prediction. A feasible solution is not an optimal bound:
consult bound_ticks and optimal separately.
"""
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from ortools.sat.python import cp_model

from .resource_dag import (Poll, Task, Schedule, ScheduleError, analyze_dependencies,
                           schedule_tasks)


class InfeasiblePipeline(ScheduleError):
    """The supplied constraints cannot be satisfied."""


@dataclass(frozen=True)
class BufferLease:
    """Bytes reserved from issue start until release end, inclusive of use."""
    issue: str
    release: str
    bytes: int


@dataclass(frozen=True)
class PipelineCase:
    """A priced candidate; callers supply the DAG implied by its knobs."""
    name: str
    tasks: Sequence[Task]
    capacities: Mapping[str, int]
    leases: Sequence[BufferLease] = ()
    memory_bytes: int = 0


@dataclass(frozen=True)
class PipelineResult:
    makespan_ticks: int
    bound_ticks: float
    optimal: bool
    starts: Mapping[str, int]
    utilization: Mapping[str, float]
    replay: Schedule
    evidence: str = "SIM-UNVALIDATED"
    deferred_polls: tuple[str, ...] = ()


def solve_pipeline(tasks: Sequence[Task], capacities: Mapping[str, int], *,
                   time_limit_s: float = 10.0,
                   leases: Sequence[BufferLease] = (),
                   memory_bytes: int = 0, warm_start: bool = False) -> PipelineResult:
    """Minimize makespan; replay selected release times in Tick's DAG engine.

    Each task claims one unit of every named resource. Leases reserve bytes
    from issue start to release end; dependencies must describe actual use.
    Replay pins solver start times, so it verifies the schedule under the same
    abstract resources, not unmodeled cache, queueing, or arbitration effects.

    With known service times the solver can defer a status read until its
    signal is visible. This prices one successful read. For different timings,
    pass the original Poll tasks to replay_with_effects to charge retries.
    """
    by_name, earliest = analyze_dependencies(tasks, capacities)
    if time_limit_s <= 0:
        raise ScheduleError("time limit must be positive")
    if type(memory_bytes) is not int or memory_bytes < 0:
        raise ScheduleError("memory_bytes must be a nonnegative integer")
    for lease in leases:
        if (not isinstance(lease, BufferLease) or lease.issue not in by_name or
                lease.release not in by_name or type(lease.bytes) is not int or
                lease.bytes <= 0 or lease.bytes > memory_bytes):
            raise ScheduleError("invalid buffer lease or memory capacity")
    if not tasks:
        replay = schedule_tasks(tasks, capacities)
        return PipelineResult(0, 0, True, {}, replay.resource_utilization, replay)
    if warm_start and leases:
        raise ValueError("Tick warm start requires buffer leases lowered to dependencies")
    deferred = tuple(t.name for t in tasks if isinstance(t, Poll))
    if deferred:
        # The hint and its resource bounds must cover exactly the intervals
        # in the model. Failed reads from eager polling are optional work.
        tasks = [Task(t.name, t.ticks, t.resources, t.depends_on, t.ready_tick)
                 if isinstance(t, Poll) else t for t in tasks]
    hint = schedule_tasks(tasks, capacities) if warm_start else None
    horizon = (hint.makespan_ticks if hint else
               max(t.ready_tick for t in tasks) + sum(t.ticks for t in tasks))
    model = cp_model.CpModel()
    starts, ends = {}, {}
    claims = {r: [] for r in capacities}
    for task in tasks:
        start = model.NewIntVar(task.ready_tick, horizon, task.name + '_start')
        end = model.NewIntVar(0, horizon, task.name + '_end')
        interval = model.NewIntervalVar(start, task.ticks, end, task.name)
        starts[task.name], ends[task.name] = start, end
        # Zero-duration fences consume no capacity in Tick.
        if task.ticks:
            for resource in task.resources:
                claims[resource].append(interval)
    for resource, intervals in claims.items():
        if intervals:
            model.AddCumulative(intervals, [1] * len(intervals), capacities[resource])
    for task in tasks:
        for dep in task.depends_on:
            model.Add(starts[task.name] >= ends[dep])
    lease_intervals, lease_demands = [], []
    for i, lease in enumerate(leases):
        duration = model.NewIntVar(0, horizon, f'lease_{i}_duration')
        model.Add(duration == ends[lease.release] - starts[lease.issue])
        lease_intervals.append(model.NewIntervalVar(
            starts[lease.issue], duration, ends[lease.release], f'lease_{i}'))
        lease_demands.append(lease.bytes)
    if lease_intervals:
        model.AddCumulative(lease_intervals, lease_demands, memory_bytes)
    makespan = model.NewIntVar(max(earliest.values()), horizon, 'makespan')
    model.AddMaxEquality(makespan, list(ends.values()))
    if hint:
        # An executable schedule bounds the horizon even when the solver
        # has only a short time budget for thousands of DMA/compute tasks.
        for span in hint.spans:
            model.add_hint(starts[span.name], span.start)
            model.add_hint(ends[span.name], span.end)
        model.add_hint(makespan, hint.makespan_ticks)
        for resource, ticks in hint.resource_busy_ticks.items():
            model.Add(makespan * capacities[resource] >= ticks)
    model.Minimize(makespan)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 1
    if hint:
        solver.parameters.cp_model_presolve = False
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        raise InfeasiblePipeline('CP-SAT: INFEASIBLE')
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ScheduleError('CP-SAT: ' + solver.StatusName(status))
    selected = {t.name: solver.Value(starts[t.name]) for t in tasks}
    replay = schedule_tasks([replace(t, ready_tick=selected[t.name]) for t in tasks], capacities)
    if any(span.start != selected[span.name] for span in replay.spans):
        raise ScheduleError('Tick replay differs from CP-SAT schedule')
    return PipelineResult(solver.Value(makespan), solver.BestObjectiveBound(),
                          status == cp_model.OPTIMAL, selected,
                          replay.resource_utilization, replay, deferred_polls=deferred)


def search_pipelines(cases: Sequence[PipelineCase], *, time_limit_s: float = 10.0):
    """Solve explicitly priced candidates; return (case, result) in finish order.

    A candidate's name can encode tile size, buffer depth, split or prefetch
    distance. Durations and dependencies are caller-provided; no interpolation
    or claim of global optimality across unlisted candidates is implied.
    """
    if not cases or len({case.name for case in cases}) != len(cases):
        raise ScheduleError("nonempty uniquely named candidates required")
    results = []
    for case in cases:
        try:
            result = solve_pipeline(case.tasks, case.capacities,
                     time_limit_s=time_limit_s, leases=case.leases,
                     memory_bytes=case.memory_bytes)
        except InfeasiblePipeline:
            continue
        results.append((case, result))
    if not results:
        raise InfeasiblePipeline("all candidates infeasible")
    return sorted(results, key=lambda pair: (pair[1].makespan_ticks, pair[0].name))


def replay_with_effects(result: PipelineResult, tasks: Sequence[Task],
                        capacities: Mapping[str, int]) -> dict:
    """Replay a solver plan with explicitly supplied additional Tick effects.

    Preserve all planned task names, and add dependencies, tasks, resources,
    or increase durations to represent queueing/coherency/contention. Planned
    start times are release times, not reservations: Tick may start later.
    Effects must be priced by the caller. Buffer lease occupancy is not tracked
    by the DAG engine; callers must encode safe reuse as dependencies.
    """
    names = {task.name for task in tasks}
    if not set(result.starts) <= names:
        raise ScheduleError('effect replay must contain all planned tasks')
    planned = [replace(task, ready_tick=max(task.ready_tick, result.starts.get(task.name, 0)))
               for task in tasks]
    replay = schedule_tasks(planned, capacities)
    return {'evidence': 'SIM-UNVALIDATED', 'planned_makespan_ticks': result.makespan_ticks,
            'solver_bound_ticks': result.bound_ticks, 'solver_optimal': result.optimal,
            'tick_makespan_ticks': replay.makespan_ticks,
            'gap_to_plan_ticks': replay.makespan_ticks - result.makespan_ticks,
            'gap_to_bound_ticks': replay.makespan_ticks - result.bound_ticks,
            'schedule': replay}
