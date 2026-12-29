"""Replay and attribute adapter-supplied workloads through the existing Tick IR."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
from typing import Mapping

from .attribution import attribute_workload
from .codec import dumps
from .event_ir import Graph
from .inventory import Quantity
from .replay import Span, replay
from .verify_schedule import verify_schedule


@dataclass(frozen=True)
class ModelWorkload:
    """Adapter output before timing. Placement and device grants enter separately."""

    graph: Graph
    event_prices: Mapping[str, Quantity]
    identity: str
    bindings: Mapping[str, dict]

    def replay(self, *, choices=None, witness=None, resource_attribution=False):
        return run(self.graph, self.event_prices, identity=self.identity, bindings=self.bindings,
                   choices=choices, witness=witness, resource_attribution=resource_attribution)


def run(graph, event_prices, *, identity, bindings=None, choices=None, witness=None,
        resource_attribution=False):
    """Return a planner witness with modeled waits and adapter-supplied bindings.

    A binding may describe backing bytes/offsets, a consumer or a placement
    reference. Tick uses the canonical graph and service prices. An optional
    solver witness replaces greedy replay after independent timing validation.
    """
    events = {event.id: event for event in graph.events}
    bindings = {} if bindings is None else bindings
    if bindings.keys() - events.keys():
        raise ValueError("binding refers to an unknown event")
    if witness is None:
        spans = replay(graph, {}, event_prices=event_prices, choices=choices)
    else:
        if choices:
            raise ValueError("solver witness requires a fixed graph")
        priced_graph = replace(graph, events=tuple(
            replace(event, service_ref=event.id) if event.service_ref is not None else event
            for event in graph.events))
        verify_schedule(priced_graph, event_prices, witness)
        spans = []
        for event_id, interval in sorted(witness.items(), key=lambda row: (row[1].start, row[0])):
            event = events[event_id]
            ready = max((witness[dep].end for dep in event.prerequisites), default=0)
            wait = "scheduled_wait" if ready < interval.start else None
            spans.append(Span(event_id, interval.start, interval.end, event.resources, ready, wait))
    wait_field = "resource_wait_ticks" if witness is None else "scheduled_wait_ticks"
    totals = defaultdict(lambda: {"calls": 0, "bytes": 0, "service_ticks": 0, wait_field: 0})
    timeline = []
    last_end = {}
    for span in spans:
        event = events[span.event_id]
        if event.service_ref is not None:
            group = totals[event.operation]
            if event.id not in last_end:
                group["calls"] += 1
                group["bytes"] += event.size.value if event.size else 0
                group[wait_field] += span.start - span.dependency_ready
            else:
                group["preempted_ticks"] = (group.get("preempted_ticks", 0)
                                             + span.start - last_end[event.id])
            group["service_ticks"] += span.end - span.start
            last_end[event.id] = span.end
        timeline.append({**asdict(span), "binding": bindings.get(span.event_id)})
    result = {
        "schema": "t64.tick.workload-result.v1", "identity": identity,
        "evidence": "modeled", "clock": "cp0_tick", "ticks_per_second": 46_875_000,
        "timing_source": "greedy_replay" if witness is None else "verified_solver_witness",
        "graph": json.loads(dumps(graph)),
        "prices": {name: asdict(price) for name, price in event_prices.items()},
        "choices": choices, "timeline": timeline, "attribution": dict(totals),
        "makespan_ticks": max((span.end for span in spans), default=0),
    }
    if resource_attribution:
        result["resource_attribution"] = attribute_workload(result)
    return result


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
