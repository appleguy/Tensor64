"""Optimize and replay a Tick resource DAG with integer service times.

The result is conditional on the supplied DAG, capacities and durations; it
is not a physical prediction. A feasible solution is not an optimal bound:
consult bound_ticks and optimal separately.
"""
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from ortools.sat.python import cp_model

from .resource_dag import Task, Schedule, ScheduleError, _validate, schedule_tasks


@dataclass(frozen=True)
class PipelineResult:
    makespan_ticks: int
    bound_ticks: float
    optimal: bool
    starts: Mapping[str, int]
    utilization: Mapping[str, float]
    replay: Schedule
    evidence: str = "SIM-UNVALIDATED"


def solve_pipeline(tasks: Sequence[Task], capacities: Mapping[str, int], *,
                   time_limit_s: float = 10.0) -> PipelineResult:
    """Minimize makespan; replay selected release times in Tick's DAG engine.

    Each task claims one unit of every named resource. Buffer lifetime must be
    expressed as dependencies or modeled separately; this API does not infer it.
    Replay pins solver start times, so it verifies the schedule under the same
    abstract resources, not unmodeled cache, queueing, or arbitration effects.
    """
    _validate(tasks, capacities)
    if time_limit_s <= 0:
        raise ScheduleError("time limit must be positive")
    if not tasks:
        replay = schedule_tasks(tasks, capacities)
        return PipelineResult(0, 0, True, {}, replay.resource_utilization, replay)
    horizon = max(t.ready_tick for t in tasks) + sum(t.ticks for t in tasks)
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
    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, list(ends.values()))
    model.Minimize(makespan)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ScheduleError('CP-SAT: ' + solver.StatusName(status))
    selected = {t.name: solver.Value(starts[t.name]) for t in tasks}
    replay = schedule_tasks([replace(t, ready_tick=selected[t.name]) for t in tasks], capacities)
    if any(replay.span(t.name).start != selected[t.name] for t in tasks):
        raise ScheduleError('Tick replay differs from CP-SAT schedule')
    return PipelineResult(solver.Value(makespan), solver.BestObjectiveBound(),
                          status == cp_model.OPTIMAL, selected,
                          replay.resource_utilization, replay)
