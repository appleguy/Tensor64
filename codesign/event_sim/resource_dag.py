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
class Poll(Task):
    """Read at demand and retry until the final dependency is visible.

    Sample at read start. Each unsuccessful read occupies the requested
    resources for ticks, then releases them for retry_ticks before retrying.
    """
    retry_ticks: int = 0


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


def analyze_dependencies(tasks: Sequence[Task], capacities: Mapping[str, int]
                         ) -> tuple[dict[str, Task], dict[str, int]]:
    """Return tasks by name and earliest finish ticks without resource conflicts.

    Include explicit releases and the final successful read of a Poll. Failed
    reads and other resource contention depend on the realized issue order.
    The graph walk is linear even if consumers are declared before producers.
    """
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
        if isinstance(task, Poll):
            _positive_int(task.retry_ticks, f"{task.name}.retry_ticks")
            if not task.depends_on or not task.ticks:
                raise ScheduleError("poll requires a signal and positive read time")
        if len(task.resources) != len(set(task.resources)):
            raise ScheduleError(f"duplicate resource on task {task.name}")
        if len(task.depends_on) != len(set(task.depends_on)):
            raise ScheduleError(f"duplicate dependency on task {task.name}")
        for resource in task.resources:
            if resource not in capacities:
                raise ScheduleError(f"unknown resource {resource} for {task.name}")
        names[task.name] = task

    # Reject undefined dependencies and cycles *before* any scheduling.
    indegree = {t.name: len(t.depends_on) for t in tasks}
    finish = {t.name: t.ready_tick for t in tasks}
    children: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        for parent in task.depends_on:
            if parent not in names:
                raise ScheduleError(f"missing dependency {parent} for {task.name}")
            children[parent].append(task.name)
    stack = [name for name, count in indegree.items() if count == 0]
    visited = 0
    while stack:
        node = stack.pop()
        visited += 1
        # Until the last predecessor is visited this is the earliest start.
        finish[node] += names[node].ticks
        for child in children[node]:
            finish[child] = max(finish[child], finish[node])
            indegree[child] -= 1
            if indegree[child] == 0:
                stack.append(child)
    if visited != len(tasks):
        raise ScheduleError("dependency cycle")
    return names, finish


def _validate(tasks: Sequence[Task], capacities: Mapping[str, int]) -> dict[str, Task]:
    return analyze_dependencies(tasks, capacities)[0]


def schedule_tasks(tasks: Sequence[Task], capacities: Mapping[str, int], *, issue_ticks=None) -> Schedule:
    """Produce deterministic earliest-eligible non-preemptive hardware spans.

    A task uses exactly one slot of each named resource for all its ticks.
    Split SP DMA, RSP compute, CPU pack, and DP submission into separate
    tasks to model their actual overlap. To model a shared bus, also claim
    a resource such as 'rdram_bus' on the phases known to monopolize it.

    Zero-tick tasks are permitted for explicit dependency fences. A fence
    is completed before starting additional work at the same tick.
    Optional issue_ticks(task, start) returns service at actual issue.
    Task.ticks remains its lower bound for the dependency traversal.
    Durations are not extrapolated or inferred from the trace.
    """
    names, earliest = analyze_dependencies(tasks, capacities)
    n = len(tasks)
    if not tasks:
        return Schedule((), 0, 0, dict(capacities),
                        {r: 0 for r in capacities},
                        {r: 0.0 for r in capacities},
                        {r: 0 for r in capacities})

    lower_bound = max(earliest.values())

    available = dict(capacities)
    completed: dict[str, int] = {}
    # Visit just the ready frontier. A one-token graph can have thousands of
    # slabs, so scanning every future slab on every DMA completion is costly.
    # Only a successful read depends on the signal. A first attempt may
    # issue as soon as the host reaches this polling site.
    prerequisites = [t.depends_on[:-1] if isinstance(t, Poll) else t.depends_on
                     for t in tasks]
    remaining = [len(deps) for deps in prerequisites]
    children = defaultdict(list)
    future, eligible = [], []
    for i, task in enumerate(tasks):
        for dep in prerequisites[i]:
            children[dep].append(i)
        if not remaining[i]:
            heappush(future, (task.ready_tick, i))
    running: list[tuple[int, int, str]] = []
    spans: dict[str, TaskSpan] = {}
    retries = {}
    retry_ready = {}
    retry_states = set()
    empty_reads = []
    wait_by_resource: dict[str, int] = defaultdict(int)
    busy_by_resource: dict[str, int] = defaultdict(int)
    now = 0
    issue_seq = 0

    def complete(name, cursor=-1):
        completed[name] = now
        retry_states.clear()
        for index in children[name]:
            remaining[index] -= 1
            if not remaining[index]:
                # A zero-duration fence can unblock an earlier declaration.
                # As in the linear scan, that task issues on the next pass
                # at this same tick, after the rest of the current pass.
                if tasks[index].ready_tick > now or index <= cursor:
                    heappush(future, (max(now, tasks[index].ready_tick), index))
                else:
                    heappush(eligible, index)

    while len(completed) != n:
        # COMPLETE before any ISSUE at the same integer tick.
        while running and running[0][0] <= now:
            _, _, name = heappop(running)
            task = names[name]
            for resource in task.resources:
                available[resource] += 1
            if name in retries:
                retry_ready[name] = now + task.retry_ticks
                heappush(future, (retry_ready[name], retries.pop(name)))
            else:
                complete(name)

        # Scan all ready tasks in fixed declaration order, potentially
        # issuing independent CPU/RSP/DP work at the same tick.
        blocked = []
        while eligible or (future and future[0][0] <= now):
            while future and future[0][0] <= now:
                heappush(eligible, heappop(future)[1])
            while eligible:
                index = heappop(eligible)
                task = tasks[index]
                if any(available[resource] < 1 for resource in task.resources):
                    blocked.append(index)
                    continue
                missed = isinstance(task, Poll) and task.depends_on[-1] not in completed
                deps = prerequisites[index] if missed else task.depends_on
                ready = max([task.ready_tick] + [completed[dep] for dep in deps])
                if isinstance(task, Poll):
                    ready = max(ready, retry_ready.get(task.name, 0))
                delay = now - ready
                ticks = task.ticks
                if issue_ticks is not None:
                    ticks = _positive_int(issue_ticks(task, now), task.name, zero_ok=True)
                    if ticks < task.ticks:
                        raise ScheduleError(f"{task.name} service below its lower bound")
                end = now + ticks
                if missed:
                    retries[task.name] = index
                    name = f"{task.name}.empty.{len(empty_reads)}"
                    if name in names:
                        raise ScheduleError(f"duplicate poll attempt: {name}")
                    empty_reads.append(TaskSpan(name, now, end, task.resources, deps, delay))
                else:
                    spans[task.name] = TaskSpan(task.name, now, end, task.resources, deps, delay)
                for resource in task.resources:
                    available[resource] -= 1
                    busy_by_resource[resource] += ticks
                    wait_by_resource[resource] += delay
                if ticks == 0:
                    for resource in task.resources:
                        available[resource] += 1
                    complete(task.name, index)
                else:
                    heappush(running, (end, issue_seq, task.name))
                    issue_seq += 1

        if len(completed) == n:
            break
        # Competing status reads can take turns on the bus forever, blocking
        # the producer of their own signal. Only compare states when no real
        # completion or future release can break the cycle. A slow SD request
        # is allowed to elicit arbitrarily many failed reads.
        if (retries and len(retries) == len(running)
                and all(tasks[i].name in retry_ready for _, i in future)):
            state = (tuple((end - now, name) for end, _, name in sorted(running)),
                     tuple(sorted((at - now, i) for at, i in future)), tuple(blocked))
            if state in retry_states:
                stalled = ", ".join(tasks[i].name for i in blocked)
                raise ScheduleError(f"polling livelock, blocked tasks: {stalled}")
            retry_states.add(state)
        next_event = [running[0][0]] if running else []
        if future:
            next_event.append(future[0][0])
        for index in blocked:
            heappush(eligible, index)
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
    return Schedule(tuple(spans[task.name] for task in tasks) + tuple(empty_reads),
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
                "name": span.name, "cat": schedule.evidence, "ph": "X",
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
