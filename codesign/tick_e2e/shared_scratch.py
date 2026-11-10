"""Validate physical reuse of the guest's global raw RSP output buffer.

Per-kernel leases describe slices, but the guest's `raw` pointer is shared by
GEMV, tiled GEMV, and attention key output. Whole-operation leases are a
conservative enclosing ownership interval; they do not claim byte-accurate
aliasing with other guest scratch or model cross-token prefetch.
"""
from dataclasses import replace
import re

from .event_ir import Graph, Lease


def attach(graph: Graph) -> Graph:
    events = {event.id: event for event in graph.events}
    order = {event.id: n for n, event in enumerate(graph.events)}
    spans = []
    for event in graph.events:
        name = event.id
        if (name.endswith('.execute') and '.attention.' not in name
                and not re.search(r'\.(eg|eu)\.execute$', name)):
            prefix = name[:-len('.execute')]
            end = prefix + '.unpack'
            if end in events and prefix + '.raw@0' in event.writes:
                spans.append((name, end))
        if name.endswith('.tile0.dma'):
            prefix = name[:-len('.tile0.dma')]
            end = prefix + '.complete'
            if end in events:
                spans.append((name, end))
        if re.fullmatch(r'p\d+\.attention\.key0\.half0', name):
            end = name[:-len('key0.half0')] + 'key7.unpack'
            if end not in events:
                raise ValueError('incomplete attention raw lifetime')
            spans.append((name, end))
    spans.sort(key=lambda span: order[span[0]])
    extra = []
    for generation, (start, end) in enumerate(spans):
        region = 'scratch.raw'
        key = f'{region}@{generation}'
        events[start] = replace(events[start], writes=events[start].writes + (key,))
        events[end] = replace(events[end], reads=events[end].reads + (key,))
        extra.append(Lease(region, generation, start, end))
    return replace(graph, events=tuple(events[event.id] for event in graph.events),
                   leases=graph.leases + tuple(extra))
