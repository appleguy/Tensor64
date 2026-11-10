"""Opt-in replacement of a canonical G3 GEMV command with SP DMA events.

The expansion is a conservative serialized execution scenario, not a model of
actual DMA overlap. Only source-known non-tiled G3 geometries are accepted.
"""
from dataclasses import replace
import re

from codesign.event_sim import g3_sim
from . import sp_gemv
from .event_ir import Graph


def expand_g3_gemv(graph: Graph, prefix: str) -> Graph:
    if not isinstance(graph, Graph) or not isinstance(prefix, str):
        raise TypeError('graph and kernel prefix required')
    match = re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(q|k|v|o|wd|ed)', prefix)
    shapes = {name: (rows, cols) for name, rows, cols in g3_sim.MATRICES}
    heads = {'token.engram_projection': (1024, 512), 'token.rank_a': (128, 512),
             'token.rank_b': (16384, 128)}
    shape = shapes[match.group(1)] if match else heads.get(prefix)
    if shape is None:
        raise ValueError('unknown or unsupported G3 GEMV')
    target = prefix + '.execute'
    original = next((e for e in graph.events if e.id == target), None)
    if (original is None or original.operation != 'rsp_command_opaque'
            or original.size is None or original.size.value != shape[0] * 4):
        raise ValueError('missing or mismatched GEMV command')
    inner = sp_gemv.expand(prefix + '.sp', *shape)
    activation = prefix + '.activation@0'
    raw = prefix + '.raw@0'
    if activation not in original.reads or raw not in original.writes:
        raise ValueError('missing GEMV buffer ownership')
    weights = tuple(x for x in original.reads if x.startswith('ring'))
    outputs = tuple(x for x in original.writes if x == raw or x.startswith('scratch.raw@'))
    first_output = next(e.id for e in inner.events if e.operation == 'sp_output_dma')
    nested = []
    for e in inner.events:
        if e.id == prefix + '.sp.begin':
            e = replace(e, operation='fence', prerequisites=original.prerequisites)
        if e.operation in ('sp_input_dma_activation', 'sp_input_dma_sums'):
            e = replace(e, reads=e.reads + (activation,))
        if e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d'):
            e = replace(e, reads=e.reads + weights)
        if e.operation == 'sp_output_dma':
            e = replace(e, writes=e.writes + outputs)
        nested.append(e)
    # The command completion remains an existing stable graph endpoint. Its
    # old opaque service is removed; internal services remain unpriced.
    done = replace(original, operation='fence', prerequisites=(prefix + '.sp.complete',),
                   resources=(), service_ref=None)
    events = []
    for e in graph.events:
        if e.id == target:
            events.extend(nested)
            events.append(done)
        else:
            events.append(e)
    leases = tuple(replace(l, acquire=first_output)
                   if l.acquire == target and (l.region == prefix + '.raw' or l.region == 'scratch.raw')
                   else l for l in graph.leases)
    return replace(graph, events=tuple(events), leases=leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + inner.omissions)))
