"""Opt-in event-frontier engine for Tick resource_dag, with the same issue policy."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from typing import Mapping, Sequence

from .resource_dag import (Poll, Schedule, ScheduleError, Task, TaskSpan,
                           analyze_dependencies, schedule_tasks)


def schedule_frontier(tasks: Sequence[Task], capacities: Mapping[str, int]) -> Schedule:
    """Visit successors on release. Scan only eligible contenders at each event.

    Preserve declaration order even for backward edges from zero-duration fences.
    Dynamic retry events use the common Tick engine. The fixed-task path
    below keeps the cheaper integer-indexed queues used in L1 search.
    """
    if any(isinstance(t, Poll) for t in tasks):
        return schedule_tasks(tasks, capacities)
    _, earliest = analyze_dependencies(tasks, capacities)
    children = defaultdict(list)
    remaining = []
    future, eligible, running = [], [], []
    ready = [t.ready_tick for t in tasks]
    free = dict(capacities)
    busy, waits = Counter(), Counter()
    spans = {}
    for i, t in enumerate(tasks):
        remaining.append(len(t.depends_on))
        for parent in t.depends_on:
            children[parent].append(i)
        if not t.depends_on:
            heappush(future, (t.ready_tick, i))

    def release(i, cursor=-1):
        t = tasks[i]
        for r in t.resources:
            free[r] += 1
        for j in children[t.name]:
            remaining[j] -= 1
            ready[j] = max(ready[j], now)
            if not remaining[j]:
                if ready[j] > now:
                    heappush(future, (ready[j], j))
                elif j > cursor:
                    heappush(eligible, j)
                else:
                    # A scan already passed this index. Issue on the next
                    # scan of this same tick after all later declarations.
                    deferred.append(j)

    now = 0
    while running or future or eligible:
        deferred = []
        while running and running[0][0] == now:
            release(heappop(running)[1])
        while future and future[0][0] == now:
            heappush(eligible, heappop(future)[1])
        blocked = []
        while eligible or deferred:
            if not eligible:
                eligible, deferred = sorted(deferred), []
            i = heappop(eligible)
            t = tasks[i]
            if any(free[r] == 0 for r in t.resources):
                blocked.append(i)
                continue
            end = now + t.ticks
            delay = now - ready[i]
            spans[i] = TaskSpan(t.name, now, end, t.resources, t.depends_on, delay)
            for r in t.resources:
                free[r] -= 1
                busy[r] += t.ticks
                waits[r] += delay
            if t.ticks:
                heappush(running, (end, i))
            else:
                release(i, i)
        eligible = sorted(blocked)
        if running or future:
            now = min(queue[0][0] for queue in (running, future) if queue)
        elif eligible:
            raise ScheduleError("blocked without a future event")

    if len(spans) != len(tasks):
        raise ScheduleError("incomplete execution")
    return Schedule(
        tuple(spans[i] for i in range(len(tasks))), now,
        max(earliest.values(), default=0),
        dict(capacities), {r: busy[r] for r in capacities},
        {r: busy[r] / (n * now) if now else 0.0 for r, n in capacities.items()},
        {r: waits[r] for r in capacities},
    )


def critical_chain(schedule: Schedule) -> list[TaskSpan]:
    """Recover one realized critical path, including waits on unit resources.

    Ties prefer explicit dependencies. A ready_tick release may leave an initial
    gap. A chain is an explanation, not a counterfactual speedup estimate.
    """
    if any(n != 1 for n in schedule.capacity.values()):
        raise ValueError("critical chain requires unit-capacity resources")
    by_name = {s.name: s for s in schedule.spans}
    finish = {(r, s.end): s for s in schedule.spans if s.end > s.start
              for r in s.resources}
    chain = []
    node = max(schedule.spans, key=lambda s: s.end, default=None)
    while node:
        chain.append(node)
        parents = [by_name[d] for d in node.dependencies]
        parents.extend(finish[r, node.start] for r in node.resources
                       if (r, node.start) in finish)
        node = next((s for s in parents if s.end == node.start), None)
    return list(reversed(chain))
