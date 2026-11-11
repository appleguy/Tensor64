"""Batch-expand the source-backed G3 kernel classes, validating at the end.

This is an explicitly partial scenario, with optional source-order overlap. Expansion is
not evidence that every guest operation, placement or resource is modelled.
The private draft only avoids repeatedly validating the entire growing graph;
the public result is always reconstructed and checked as a normal Graph.
"""
import re
from dataclasses import dataclass

from .dma_expansion import expand_g3_expert, expand_g3_gemv, expand_g3_tiled
from .event_ir import Graph
from .sp_attention import expand_half


@dataclass(frozen=True)
class _Draft(Graph):
    def __post_init__(self):
        pass


def expand_all(graph: Graph, *, tiled: bool = True, overlap: bool = False) -> Graph:
    if not isinstance(graph, Graph) or type(tiled) is not bool or type(overlap) is not bool:
        raise TypeError('graph and boolean tiled flag required')
    targets = []
    for e in graph.events:
        if e.operation == 'rsp_command_opaque':
            if re.fullmatch(r'p\d+\.attention\.(key|value)[0-7]\.(half0|execute)', e.id):
                targets.append(('attention', e.id))
            elif re.fullmatch(r'p\d+\.(eg|eu)\.execute', e.id):
                targets.append(('expert', e.id[:-8]))
            elif e.id.endswith('.execute'):
                targets.append(('gemv', e.id[:-8]))
            else:
                raise ValueError('unsupported opaque command: ' + e.id)
        elif tiled and re.fullmatch(r'p\d+\.(wg|wu)\.tile0\.compute', e.id):
            targets.append(('tiled', e.id[:-len('.tile0.compute')]))
    draft = _Draft(graph.events, graph.leases, graph.complete, graph.omissions)
    funcs = {'attention': expand_half, 'expert': expand_g3_expert,
             'gemv': expand_g3_gemv, 'tiled': expand_g3_tiled}
    for kind, name in targets:
        draft = funcs[kind](draft, name, overlap=overlap)
    return Graph(draft.events, draft.leases, draft.complete, draft.omissions)
