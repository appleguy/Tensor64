"""Conservative ownership of the physical SP DMEM across overlay commands.

An RSP command owns the shared DMEM from command execution to return. Tiled
FFN additionally includes its counter init through the command-done fence.
This checks cross-command reuse; it does not price the single-port DMA/RSP
contention or model overlay load/restore instructions.
"""
from dataclasses import replace
import re

from .event_ir import Graph, Lease


def attach(graph: Graph) -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    by = {e.id: e for e in graph.events}
    spans = []
    for event in graph.events:
        if event.operation == 'rsp_command_opaque':
            spans.append((event.id, event.id))
        elif re.fullmatch(r'p\d+\.(wg|wu)\.init_done', event.id):
            end = event.id[:-len('init_done')] + 'rsp_done'
            if end not in by:
                raise ValueError('missing tiled command completion')
            spans.append((event.id, end))
    leases = []
    for gen, (start, end) in enumerate(spans):
        key = f'scratch.sp_dmem@{gen}'
        by[start] = replace(by[start], writes=by[start].writes + (key,))
        by[end] = replace(by[end], reads=by[end].reads + (key,))
        leases.append(Lease('scratch.sp_dmem', gen, start, end))
    return replace(graph, events=tuple(by[e.id] for e in graph.events),
                   leases=graph.leases + tuple(leases))
