"""Validate reuse of the guest's raw output and attention/expert scratch buffers.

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
    # The queued expert results are stored inside state.kdots after attention
    # has consumed its last key dot. Track the enclosing physical region in
    # addition to the already tracked per-head and per-expert slices.
    for index in range(20):
        p = f'p{index:02d}'
        for generation, phase in ((index * 2, 'attention'), (index * 2 + 1, 'expert')):
            key = f'scratch.kdots@{generation}'
            if phase == 'attention':
                start, end = p + '.attention.key0.unpack', p + '.attention.softmax7'
                writes = [p + f'.attention.key{h}.unpack' for h in range(8)]
                reads = [p + f'.attention.softmax{h}' for h in range(8)]
            else:
                start, end = p + '.expert_raw_prepare', p + '.eu.unpack'
                writes = [start, p + '.eg.execute', p + '.eu.execute']
                reads = [p + f'.{n}.{op}' for n in ('eg', 'eu') for op in ('invalidate', 'unpack')]
            if any(name not in events for name in writes + reads):
                raise ValueError('incomplete kdots ownership recipe')
            for name in writes:
                events[name] = replace(events[name], writes=events[name].writes + (key,))
            for name in reads:
                events[name] = replace(events[name], reads=events[name].reads + (key,))
            extra.append(Lease('scratch.kdots', generation, start, end))
    return replace(graph, events=tuple(events[event.id] for event in graph.events),
                   leases=graph.leases + tuple(extra))
