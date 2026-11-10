"""Deterministic, non-preemptive replay of fully priced canonical graphs.

CPU operations must already be split at interrupt checkpoints. This backend
makes no claim to model interrupt arrival or priority.
"""
from __future__ import annotations

import heapq
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Mapping

from .event_ir import Graph
from .inventory import Quantity


@dataclass(frozen=True)
class Span:
    event_id: str
    start: int
    end: int
    resources: tuple[str, ...]
    dependency_ready: int
    wait_reason: str | None


def replay(graph: Graph, prices: Mapping[str, Quantity]) -> tuple[Span, ...]:
    """Schedule eligible events in lexical ID order, with atomic resources.

    Prices are keyed by service reference, as in Graph.bind_services. Missing
    prices and incomplete graphs fail closed rather than yielding predictions.
    """
    bound = graph.bind_services(prices)
    events = {e.id: e for e in graph.events}
    children = defaultdict(list)
    pending = {e.id: len(e.prerequisites) for e in graph.events}
    for event in graph.events:
        for dep in event.prerequisites:
            children[dep].append(event.id)
    ready = {key for key, count in pending.items() if not count}
    running = []
    occupied = set()
    dep_ready = defaultdict(int)
    blocked = set()
    spans = []
    now = 0
    while ready or running:
        started = False
        for key in sorted(ready):
            event = events[key]
            if occupied.intersection(event.resources):
                blocked.add(key)
                continue
            ready.remove(key)
            occupied.update(event.resources)
            duration = bound[key].value if key in bound else 0
            spans.append(Span(key, now, now + duration, event.resources,
                              dep_ready[key], 'resource' if key in blocked else
                              ('dependency' if dep_ready[key] else None)))
            heapq.heappush(running, (now + duration, key))
            started = True
        if running:
            # Process all completions at this tick before arbitrating again.
            now = running[0][0]
            while running and running[0][0] == now:
                _, key = heapq.heappop(running)
                occupied.difference_update(events[key].resources)
                for child in children[key]:
                    pending[child] -= 1
                    dep_ready[child] = max(dep_ready[child], now)
                    if pending[child] == 0:
                        ready.add(child)
        elif not started:
            raise RuntimeError('replay deadlock')
    return tuple(spans)


def timeline_json(spans: tuple[Span, ...]) -> str:
    return json.dumps([asdict(s) for s in spans], separators=(',', ':'))


def perfetto_json(spans: tuple[Span, ...], ticks_per_second: int) -> str:
    """Chrome trace JSON; caller explicitly supplies the clock frequency."""
    if type(ticks_per_second) is not int or ticks_per_second <= 0:
        raise ValueError('positive clock frequency required')
    trace = []
    for span in spans:
        for resource in span.resources or ('markers',):
            trace.append({'name': span.event_id, 'ph': 'X', 'pid': 1,
                          'tid': resource, 'ts': span.start * 1000000 / ticks_per_second,
                          'dur': (span.end - span.start) * 1000000 / ticks_per_second,
                          'args': {'wait_reason': span.wait_reason}})
    return json.dumps({'traceEvents': trace}, separators=(',', ':'))
