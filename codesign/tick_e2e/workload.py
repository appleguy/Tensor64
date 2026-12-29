"""Replay and attribute adapter-supplied workloads through the existing Tick IR."""
from collections import defaultdict
from dataclasses import asdict
import json

from .codec import dumps
from .replay import replay


def run(graph, event_prices, *, identity, bindings=None, choices=None):
    """Return a planner witness with modeled waits and adapter-supplied bindings.

    A binding may describe backing bytes/offsets, a consumer or a placement
    reference. Tick only uses the canonical graph and service prices.
    """
    events = {event.id: event for event in graph.events}
    bindings = {} if bindings is None else bindings
    if bindings.keys() - events.keys():
        raise ValueError("binding refers to an unknown event")
    spans = replay(graph, {}, event_prices=event_prices, choices=choices)
    totals = defaultdict(lambda: {"calls": 0, "bytes": 0, "service_ticks": 0,
                                  "resource_wait_ticks": 0})
    timeline = []
    for span in spans:
        event = events[span.event_id]
        if event.service_ref is not None:
            group = totals[event.operation]
            group["calls"] += 1
            group["bytes"] += event.size.value if event.size else 0
            group["service_ticks"] += span.end - span.start
            group["resource_wait_ticks"] += span.start - span.dependency_ready
        timeline.append({**asdict(span), "binding": bindings.get(span.event_id)})
    return {
        "schema": "t64.tick.workload-result.v1", "identity": identity,
        "evidence": "modeled", "clock": "cp0_tick", "ticks_per_second": 46_875_000,
        "graph": json.loads(dumps(graph)),
        "prices": {name: asdict(price) for name, price in event_prices.items()},
        "choices": choices, "timeline": timeline, "attribution": dict(totals),
        "makespan_ticks": max((span.end for span in spans), default=0),
    }


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
