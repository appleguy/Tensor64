"""Generic deterministic resource/DAG scheduler for Tick-family experiments.

It is deliberately independent of model-token traces, SimPy installation,
the ROM and physical calibration. Tasks represent *work* with known integer
duration and resources, rather than post-hoc observed time spans.

The order at the same tick is finish/release -> dependency ready -> issue.
Ready competing tasks issue in declaration order. Acquiring multiple
resources is atomic, with no hold-and-wait deadlock.

Nothing in this module's output is MEASURED-PHYS or calibrated by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict
from heapq import heappop, heappush
from typing import Mapping, Sequence


class ScheduleError(ValueError):
    """Invalid resource, dependency, duration, or impossible schedule."""


@dataclass(frozen=True)
class Task:
    name: str
    ticks: int
    resources: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    ready_tick: int = 0


@dataclass(frozen=True)
class TaskSpan:
    name: str
    start: int
    end: int
    resources: tuple[str, ...]
    dependencies: tuple[str, ...]
    wait_ticks: int


@dataclass(frozen=True)
class Schedule:
    spans: tuple[TaskSpan, ...]
    makespan_ticks: int
    dependency_lower_bound_ticks: int
    capacity: Mapping[str, int]
    resource_busy_ticks: Mapping[str, int]
    resource_utilization: Mapping[str, float]
    resource_wait_ticks: Mapping[str, int]
    evidence: str = "SIM-UNVALIDATED"

    def span(self, name: str) -> TaskSpan:
        for result in self.spans:
            if result.name == name:
                return result
        raise KeyError(name)


def _positive_int(value: object, label: str, zero_ok: bool = False) -> int:
    # Avoid bool silently passing as integer.
    if type(value) is not int or value < (0 if zero_ok else 1):
        raise ScheduleError(f"{label} must be a nonnegative integer"
                            if zero_ok else f"{label} must be a positive integer")
    return value


def _validate(tasks: Sequence[Task], capacities: Mapping[str, int]) -> dict[str, Task]:
    if not isinstance(tasks, (list, tuple)):
        raise ScheduleError("tasks must be a sequence")
    if not isinstance(capacities, Mapping):
        raise ScheduleError("capacities must be a mapping")
    for resource, capacity in capacities.items():
        if not isinstance(resource, str) or not resource.strip():
            raise ScheduleError("resource names must be nonempty strings")
        _positive_int(capacity, f"capacity {resource}")
    names: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise ScheduleError("each task must be a Task")
        if not isinstance(task.name, str) or not task.name.strip():
            raise ScheduleError("task name must be a nonempty string")
        if task.name in names:
            raise ScheduleError(f"duplicate task: {task.name}")
        _positive_int(task.ticks, f"{task.name}.ticks", zero_ok=True)
        _positive_int(task.ready_tick, f"{task.name}.ready_tick", zero_ok=True)
        if len(task.resources) != len(set(task.resources)):
            raise ScheduleError(f"duplicate resource on task {task.name}")
        if len(task.depends_on) != len(set(task.depends_on)):
            raise ScheduleError(f"duplicate dependency on task {task.name}")
        for resource in task.resources:
            if resource not in capacities:
                raise ScheduleError(f"unknown resource {resource} for {task.name}")
        names[task.name] = task

    # Reject undefined dependencies and cycles *before* any scheduling.
    indegree = {name: 0 for name in names}
    children: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        for parent in task.depends_on:
            if parent not in names:
                raise ScheduleError(f"missing dependency {parent} for {task.name}")
            indegree[task.name] += 1
            children[parent].append(task.name)
    stack = [name for name, count in indegree.items() if count == 0]
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                stack.append(child)
    if visited != len(tasks):
        raise ScheduleError("dependency cycle")
    return names


def schedule_tasks(tasks: Sequence[Task], capacities: Mapping[str, int]) -> Schedule:
    """Produce deterministic earliest-eligible non-preemptive hardware spans.

    A task uses exactly one slot of each named resource for all its ticks.
    Split SP DMA, RSP compute, CPU pack, and DP submission into separate
    tasks to model their actual overlap. To model a shared bus, also claim
    a resource such as 'rdram_bus' on the phases known to monopolize it.

    Zero-tick tasks are permitted for explicit dependency fences. A fence
    is completed before starting additional work at the same tick.
    Durations are not extrapolated or inferred from the trace.
    """
    names = _validate(tasks, capacities)
    n = len(tasks)
    if not tasks:
        return Schedule((), 0, 0, dict(capacities),
                        {r: 0 for r in capacities},
                        {r: 0.0 for r in capacities},
                        {r: 0 for r in capacities})

    # Pre-resource critical path including release times.
    earliest: dict[str, int] = {}
    for _ in range(n):
        changed = False
        for task in tasks:
            if task.name in earliest:
                continue
            if all(parent in earliest for parent in task.depends_on):
                first = max([task.ready_tick] +
                            [earliest[parent] for parent in task.depends_on])
                earliest[task.name] = first + task.ticks
                changed = True
        if not changed:
            break
    lower_bound = max(earliest.values())

    available = dict(capacities)
    completed: dict[str, int] = {}
    started: set[str] = set()
    running: list[tuple[int, int, str]] = []
    spans: dict[str, TaskSpan] = {}
    wait_by_resource: dict[str, int] = defaultdict(int)
    busy_by_resource: dict[str, int] = defaultdict(int)
    now = 0
    issue_seq = 0
    while len(completed) != n:
        # COMPLETE before any ISSUE at the same integer tick.
        while running and running[0][0] <= now:
            _, _, name = heappop(running)
            task = names[name]
            for resource in task.resources:
                available[resource] += 1
            completed[name] = now

        # Scan all ready tasks in fixed declaration order, potentially
        # issuing independent CPU/RSP/DP work at the same tick.
        progressed = True
        while progressed:
            progressed = False
            for task in tasks:
                if task.name in started or task.ready_tick > now:
                    continue
                if any(dep not in completed for dep in task.depends_on):
                    continue
                if any(available[resource] < 1 for resource in task.resources):
                    continue
                ready = max([task.ready_tick] +
                            [completed[dep] for dep in task.depends_on])
                delay = now - ready
                end = now + task.ticks
                started.add(task.name)
                spans[task.name] = TaskSpan(task.name, now, end,
                    task.resources, task.depends_on, delay)
                for resource in task.resources:
                    available[resource] -= 1
                    busy_by_resource[resource] += task.ticks
                    wait_by_resource[resource] += delay
                if task.ticks == 0:
                    for resource in task.resources:
                        available[resource] += 1
                    completed[task.name] = now
                    progressed = True
                else:
                    heappush(running, (end, issue_seq, task.name))
                    issue_seq += 1

        if len(completed) == n:
            break
        next_event = [running[0][0]] if running else []
        next_event.extend(task.ready_tick for task in tasks
                          if task.name not in started
                          and task.ready_tick > now
                          and all(dep in completed for dep in task.depends_on))
        if not next_event:
            raise ScheduleError("scheduling deadlock: no runnable or future task")
        next_tick = min(next_event)
        if next_tick <= now:
            raise ScheduleError("scheduler made no forward progress")
        now = next_tick

    wall = max(span.end for span in spans.values())
    utilization = {resource:
        (busy_by_resource[resource] / (wall * capacity) if wall else 0.0)
        for resource, capacity in capacities.items()}
    if any(value > 1 + 1e-12 for value in utilization.values()):
        raise ScheduleError("resource overcommitted")
    return Schedule(tuple(spans[task.name] for task in tasks),
                    wall, lower_bound, dict(capacities),
                    {k: busy_by_resource[k] for k in capacities},
                    utilization,
                    {k: wait_by_resource[k] for k in capacities})


def chrome_trace(schedule: Schedule, ticks_per_second: int,
                 title: str = "generic resource schedule") -> dict:
    """Export a Chrome/Perfetto trace with explicitly simulated provenance."""
    _positive_int(ticks_per_second, "ticks_per_second")
    events = [{"name": "process_name", "ph": "M", "pid": 1, "tid": 0,
               "args": {"name": title, "evidence": schedule.evidence}}]
    tracks = sorted(schedule.capacity)
    for index, resource in enumerate(tracks):
        events.append({"name": "thread_name", "ph": "M", "pid": 1,
                       "tid": index + 1, "args": {"name": resource}})
    for span in schedule.spans:
        for resource in span.resources:
            events.append({
                "name": span.name, "cat": "SIM-UNVALIDATED", "ph": "X",
                "pid": 1, "tid": tracks.index(resource) + 1,
                "ts": span.start * 1_000_000 / ticks_per_second,
                "dur": (span.end-span.start) * 1_000_000 / ticks_per_second,
                "args": {"evidence": schedule.evidence,
                         "wait_ticks": span.wait_ticks,
                         "dependencies": list(span.dependencies)},
            })
    return {"traceEvents": events,
            "displayTimeUnit": "ms",
            "metadata": {"provenance": schedule.evidence,
                         "ticks_per_second": ticks_per_second,
                         "makespan_ticks": schedule.makespan_ticks}}
