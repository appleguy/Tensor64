"""Immutable dependency graph and explicit service binding for Tick and CP-SAT.

The graph contains no implicit schedule, inferred durations or resource order.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Mapping

from .inventory import Quantity
from .spec import UnpricedService


@dataclass(frozen=True)
class Event:
    id: str
    operation: str
    prerequisites: tuple[str, ...]
    resources: tuple[str, ...]
    source: str
    service_ref: str | None = None
    size: Quantity | None = None


@dataclass(frozen=True)
class Graph:
    events: tuple[Event, ...]

    def __post_init__(self):
        by_id = {e.id: e for e in self.events}
        if len(by_id) != len(self.events):
            raise ValueError('duplicate event id')
        indegree = {}; children = defaultdict(list)
        for event in self.events:
            if not event.id or not event.operation or not event.source:
                raise ValueError('event requires id, operation and source')
            if len(set(event.prerequisites)) != len(event.prerequisites):
                raise ValueError('duplicate prerequisite')
            if len(set(event.resources)) != len(event.resources):
                raise ValueError('duplicate resource')
            if event.resources and not event.service_ref:
                raise ValueError('resource work requires service reference')
            indegree[event.id] = len(event.prerequisites)
            for dep in event.prerequisites:
                if dep not in by_id:
                    raise ValueError(f'missing prerequisite: {dep}')
                children[dep].append(event.id)
        ready = deque(k for k, n in indegree.items() if n == 0)
        visited = 0
        while ready:
            key = ready.popleft(); visited += 1
            for child in children[key]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(self.events):
            raise ValueError('dependency cycle')

    def bind_services(self, prices: Mapping[str, Quantity]) -> dict[str, Quantity]:
        """No scheduling is allowed when any required service is unpriced."""
        result = {}
        for event in self.events:
            if event.service_ref is None:
                continue
            price = prices.get(event.service_ref)
            if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
                raise UnpricedService(event.service_ref)
            result[event.id] = price
        return result
