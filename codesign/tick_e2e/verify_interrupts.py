"""Independent checker for segmented canonical-IR interrupt witnesses."""
from collections import defaultdict
from typing import Mapping

from .event_ir import Graph, IncompleteGraphError
from .inventory import Quantity
from .spec import UnpricedService
from .verify_schedule import Interval


def verify_interrupt_schedule(graph: Graph, prices: Mapping[str, Quantity],
                              witness: Mapping[str, tuple[Interval, ...]], *,
                              choices: Mapping[str, str] | None = None) -> int:
    """Check timing, dependencies, resource ownership and ISR urgency.

    Absent alternatives have no witness and behave as zero-time dependency
    pass-throughs. Interruptible CPU work may be split only around ISR service.
    """
    if not graph.complete:
        raise IncompleteGraphError('partial graph: ' + ', '.join(graph.omissions))
    events = {e.id: e for e in graph.events}
    groups = defaultdict(set)
    for e in graph.events:
        if e.alt_group is not None:
            groups[e.alt_group].add(e.alt_choice)
    choices = {} if choices is None else dict(choices)
    if set(choices) != set(groups) or any(choices[g] not in v for g, v in groups.items()):
        raise ValueError('missing or unknown alternative choice')
    present = {e.id for e in graph.events if e.alt_group is None or choices[e.alt_group] == e.alt_choice}
    if set(witness) != present:
        raise ValueError('witness event set does not match present events')
    for lease in graph.leases:
        if (lease.acquire in present) != (lease.release in present):
            raise ValueError('alternative leaves an unclosed lease')
    resources = defaultdict(list)
    for key in present:
        e = events[key]
        spans = witness[key]
        if not isinstance(spans, tuple) or not spans:
            raise ValueError(f'missing intervals: {key}')
        duration = 0
        if e.service_ref:
            price = prices.get(e.service_ref)
            if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
                raise UnpricedService(e.service_ref)
            duration = price.value
        if len(spans) > 1 and not e.interruptible_at:
            raise ValueError(f'atomic event split: {key}')
        for i, span in enumerate(spans):
            if (not isinstance(span, Interval) or type(span.start) is not int or type(span.end) is not int
                    or span.start < 0 or span.end < span.start
                    or (i and spans[i-1].end > span.start)):
                raise ValueError(f'invalid interval: {key}')
            if span.end > span.start:
                for resource in e.resources:
                    resources[resource].append((span.start, span.end, key))
        if sum(x.end - x.start for x in spans) != duration:
            raise ValueError(f'incorrect duration: {key}')
    for resource, claims in resources.items():
        claims.sort()
        for left, right in zip(claims, claims[1:]):
            if left[1] > right[0]:
                raise ValueError(f'resource overlap: {resource}: {left[2]}, {right[2]}')
    triggers = defaultdict(list)
    for key in present:
        e = events[key]
        if e.kind == 'isr':
            if e.triggered_by not in present:
                raise ValueError('present ISR has absent trigger')
            triggers[e.triggered_by].append(key)
    visiting, done = set(), {}
    def finish(key):
        if key in done:
            return done[key]
        if key in visiting:
            raise ValueError('dependency cycle introduced by ISR completion fence')
        visiting.add(key)
        e = events[key]
        deps = set(e.prerequisites)
        if e.kind != 'isr':
            for dep in e.prerequisites:
                deps.update(triggers[dep])
        ready = max((finish(dep) for dep in deps), default=0)
        if key in present:
            if witness[key][0].start < ready:
                raise ValueError(f'dependency violation: {key}')
            end = witness[key][-1].end
        else:
            end = ready
        visiting.remove(key)
        done[key] = end
        return end
    for key in events:
        finish(key)
    cpu = sorted(resources['cpu'])
    for key in present:
        e = events[key]
        if e.kind != 'isr':
            continue
        arrival = witness[e.triggered_by][-1].end
        start = witness[key][0].start
        # Delay is legal only while CPU executes an atomic operation or an
        # ISR already underway. A fresh ordinary operation cannot jump a queue.
        cursor = arrival
        for begin, end, owner in cpu:
            if end <= cursor or begin >= start:
                continue
            other = events[owner]
            other_arrival = (witness[other.triggered_by][-1].end
                             if other.kind == 'isr' else None)
            if (begin > cursor or (other.kind != 'isr' and
                                   (other.interruptible_at or begin >= arrival)) or
                    (other.kind == 'isr' and begin >= arrival and
                     (other_arrival, owner) > (arrival, key))):
                raise ValueError(f'ISR priority violation: {key}')
            cursor = min(end, start)
        if cursor < start:
            raise ValueError(f'ISR priority violation: {key}')
    for key in present:
        spans = witness[key]
        if len(spans) > 1:
            for left, right in zip(spans, spans[1:]):
                if not any(events[owner].kind == 'isr' and begin == left.end
                           and end <= right.start for begin, end, owner in cpu):
                    raise ValueError(f'non-ISR preemption: {key}')
    return max(done.values(), default=0)
