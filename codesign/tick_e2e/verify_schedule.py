"""Independent validation of a fixed canonical Event IR schedule.

This checks exactly the constraints represented by Graph, not interrupt priority
or alternative selection, which are not represented in the current IR.
"""
from dataclasses import dataclass
from typing import Mapping

from .event_ir import Graph
from .inventory import Quantity


@dataclass(frozen=True)
class Interval:
    start: int
    end: int


def verify_schedule(graph: Graph, prices: Mapping[str, Quantity],
                    witness: Mapping[str, Interval]) -> int:
    """Validate a complete fixed-graph witness and return its makespan.

    Half-open intervals allow adjacent claims; zero-duration events claim no
    resource. Missing and extra events are rejected, including zero-cost fences.
    Alternatives must be projected first; interrupt-priority graphs require the
    segmented interrupt verifier.
    """
    if any(event.alt_group is not None for event in graph.events):
        raise ValueError('schedule verification requires fixed alternative choices')
    if any(event.kind == 'isr' for event in graph.events):
        raise ValueError('interrupt-priority graphs require the interrupt verifier')
    durations = graph.bind_services(prices)
    ids = {event.id for event in graph.events}
    if set(witness) != ids:
        raise ValueError('witness event set does not match graph')
    resources = {}
    for event in graph.events:
        interval = witness[event.id]
        if (not isinstance(interval, Interval) or type(interval.start) is not int
                or type(interval.end) is not int or interval.start < 0
                or interval.end < interval.start):
            raise ValueError(f'invalid interval: {event.id}')
        duration = durations[event.id].value if event.service_ref else 0
        if interval.end - interval.start != duration:
            raise ValueError(f'incorrect duration: {event.id}')
        for dep in event.prerequisites:
            # Validate every interval before relying on its fields.
            other = witness[dep]
            if not isinstance(other, Interval) or type(other.end) is not int:
                raise ValueError(f'invalid interval: {dep}')
            if other.end > interval.start:
                raise ValueError(f'dependency violation: {dep} -> {event.id}')
        if duration:
            for resource in event.resources:
                resources.setdefault(resource, []).append((interval.start, interval.end, event.id))
    for resource, claims in resources.items():
        claims.sort()
        for left, right in zip(claims, claims[1:]):
            if left[1] > right[0]:
                raise ValueError(f'resource overlap: {resource}: {left[2]}, {right[2]}')
    return max((interval.end for interval in witness.values()), default=0)
