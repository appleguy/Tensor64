"""Deterministic, strictly priced replay of canonical event graphs."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Mapping

from .event_ir import Graph, IncompleteGraphError
from .spec import UnpricedService
from .inventory import Quantity


@dataclass(frozen=True)
class Span:
    event_id: str
    start: int
    end: int
    resources: tuple[str, ...]
    dependency_ready: int
    wait_reason: str | None


def replay(graph: Graph, prices: Mapping[str, Quantity], *,
           choices: Mapping[str, str] | None = None,
           event_prices: Mapping[str, Quantity] | None = None,
           pi_fifo: bool | str = False) -> tuple[Span, ...]:
    """Replay explicit choices; ISR arrivals preempt interruptible CPU work.

    prices is keyed by service_ref; alternatively pass event_prices keyed by
    event id (as returned by price_graph) and an empty prices mapping.
    Nonempty interruptible_at declares preemptible work. Its offsets are not
    enforced here or by the current single-ISR solver: both model preemption
    at the exact interrupt arrival. Checkpoint-restricted behavior is not yet
    implemented.
    """
    # pi_fifo='input_first': PI requests that are not ring loads (SD/input handoff) win a tie against ring loads, FIFO
    # within each class (console PI window lines: pass 0 starts 0.9 ms after the in-flight load's issue at every kv).
    # pi_fifo: PI requests tied at one arbitration instant go oldest-ready first
    # instead of by event id, so a ring prefetch phase cannot starve an earlier SD/input request.
    if event_prices is not None and prices:
        raise ValueError('provide service-ref or event-id prices, not both')
    if not graph.complete:
        raise IncompleteGraphError('partial graph: ' + ', '.join(graph.omissions))
    events = {e.id: e for e in graph.events}
    groups = defaultdict(set)
    for e in graph.events:
        if e.alt_group is not None:
            groups[e.alt_group].add(e.alt_choice)
    choices = {} if choices is None else dict(choices)
    if set(choices) != set(groups) or any(choices[g] not in opts for g, opts in groups.items()):
        raise ValueError('missing or unknown alternative choice')
    present = {e.id for e in graph.events if e.alt_group is None or choices[e.alt_group] == e.alt_choice}
    graph.validate_presence(present)
    durations = {}
    for key in present:
        e = events[key]
        if e.service_ref is not None:
            price = event_prices.get(e.id) if event_prices is not None else prices.get(e.service_ref)
            if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
                raise UnpricedService(e.id if event_prices is not None else e.service_ref)
            durations[key] = price.value
        else:
            durations[key] = 0
    # Absent nodes are zero-cost dependency pass-throughs. Retain them in the
    # dependency graph so their predecessors are inherited transitively.
    triggers = defaultdict(list)
    for e in graph.events:
        if e.id in present and e.kind == 'isr':
            if e.triggered_by not in present:
                raise ValueError('present ISR has absent trigger')
            triggers[e.triggered_by].append(e.id)
    deps = {}
    for e in graph.events:
        ds = set(e.prerequisites)
        if e.kind != 'isr':
            for dep in e.prerequisites:
                ds.update(triggers[dep])
        deps[e.id] = ds
    children = defaultdict(list)
    for key, ds in deps.items():
        for dep in ds:
            children[dep].append(key)
    pending = {key: len(ds) for key, ds in deps.items()}
    ready = {key for key, n in pending.items() if not n}
    dep_ready = defaultdict(int)
    remaining = {key: durations.get(key, 0) for key in events}
    running = {}  # id -> (start, end)
    occupied = {}
    blocked = {}
    spans = []
    now = 0
    done = 0
    def finish(key):
        nonlocal done
        done += 1
        for child in children[key]:
            pending[child] -= 1
            dep_ready[child] = max(dep_ready[child], now)
            if pending[child] == 0:
                ready.add(child)
    while done < len(events):
        # Drain absent nodes before arbitration so an ISR made ready by a
        # zero-cost dependency takes priority at this same tick.
        absent = sorted(ready - present)
        if absent:
            for key in absent:
                ready.remove(key)
                finish(key)
            continue
        isrs = sorted(k for k in ready if events[k].kind == 'isr')
        if isrs and 'cpu' in occupied:
            current = occupied['cpu']
            op = events[current]
            if op.kind == 'op' and op.interruptible_at:
                start, end = running.pop(current)
                remaining[current] = end - now
                occupied.pop('cpu')
                spans.append(Span(current, start, now, op.resources, dep_ready[current], blocked.get(current)))
                blocked[current] = 'preempted_by_isr'
                ready.add(current)
            elif op.kind == 'op':
                for key in isrs:
                    blocked[key] = 'isr_blocked_by_atomic'
        issued_zero = False
        def pi_key(k):
            if not (pi_fifo and 'pi' in events[k].resources):
                return (0, 0)
            return ((1 if '.load' in k else 0) if pi_fifo == 'input_first' else 0, dep_ready[k])
        for key in sorted(ready, key=lambda k: (-events[k].priority, *pi_key(k), k)):
            e = events[key]
            if any(r in occupied for r in e.resources):
                blocked.setdefault(key, 'resource')
                continue
            ready.remove(key)
            start, end = now, now + remaining[key]
            if end == now:
                spans.append(Span(key, start, end, e.resources, dep_ready[key], blocked.get(key)))
                finish(key)
                issued_zero = True
                break
            running[key] = (start, end)
            for resource in e.resources:
                occupied[resource] = key
        if issued_zero:
            continue
        if not running:
            raise ValueError('dependency cycle introduced by ISR completion fence')
        now = min(end for start, end in running.values())
        for key in sorted(k for k, (_, end) in running.items() if end == now):
            start, end = running.pop(key)
            e = events[key]
            for resource in e.resources:
                del occupied[resource]
            spans.append(Span(key, start, end, e.resources, dep_ready[key],
                              blocked.get(key, 'dependency' if dep_ready[key] else None)))
            finish(key)
    return tuple(sorted(spans, key=lambda s: (s.start, -events[s.event_id].priority, s.event_id, s.end)))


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
