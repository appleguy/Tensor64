"""Opt-in replacement of a canonical G3 GEMV command with SP DMA events.

The default is a conservative serialized scenario. GEMV classes optionally expose the source prefetch partial order without
pricing DMEM contention.
Only source-known G3 geometries are accepted; fenced tiles retain their
output DMA and counter ordering.
"""
from dataclasses import replace
import re

from codesign.event_sim import g3_sim
from . import sp_gemv, sp_gemv_overlap
from .event_ir import Graph


def expand_g3_gemv(graph: Graph, prefix: str, *, overlap: bool = False) -> Graph:
    if type(overlap) is not bool:
        raise TypeError('overlap must be boolean')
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
    inner = (sp_gemv_overlap if overlap else sp_gemv).expand(prefix + '.sp', *shape)
    activation = prefix + '.activation@0'
    raw = prefix + '.raw@0'
    if activation not in original.reads or raw not in original.writes:
        raise ValueError('missing GEMV buffer ownership')
    weights = tuple(x for x in original.reads if x.startswith(('ring', 'resident.', 'cart_stage.')))
    outputs = tuple(x for x in original.writes if x == raw or x.startswith('scratch.raw@'))
    first_output = next(e.id for e in inner.events if e.operation == 'sp_output_dma')
    nested = []
    for e in inner.events:
        if e.id == prefix + '.sp.begin':
            e = replace(e, operation='fence', prerequisites=original.prerequisites,
                        writes=e.writes + tuple(x for x in original.writes if x.startswith('scratch.sp_dmem@')))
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
                   else replace(l, acquire=prefix + '.sp.begin') if l.acquire == target and l.region == 'scratch.sp_dmem'
                   else l for l in graph.leases)
    return replace(graph, events=tuple(events), leases=leases + inner.leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + inner.omissions)))


def expand_g3_tiled(graph: Graph, prefix: str, *, overlap: bool = False) -> Graph:
    """Expand fenced gate/up tiles without moving output/counter fences."""
    if type(overlap) is not bool:
        raise TypeError('overlap must be boolean')
    if not isinstance(graph, Graph) or not isinstance(prefix, str):
        raise TypeError('graph and kernel prefix required')
    if not re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(wg|wu)', prefix):
        raise ValueError('unknown G3 tiled GEMV')
    by_id = {e.id: e for e in graph.events}
    chunks = g3_sim.F // 32
    first = by_id.get(prefix + '.tile0.compute')
    if first is None or first.operation != 'rsp_tile_compute':
        raise ValueError('missing or already expanded tiled GEMV')
    activation = prefix + '.activation@0'
    if activation not in first.reads:
        raise ValueError('missing activation ownership')
    weights = tuple(x for x in first.reads if x.startswith(('ring', 'cart_stage.')))
    inner = (sp_gemv_overlap if overlap else sp_gemv).expand(prefix + '.sp', g3_sim.F, g3_sim.D)
    buckets = [[] for _ in range(chunks)]
    tile = 0
    last_compute = {}
    for e in inner.events:
        if e.id == prefix + '.sp.complete':
            continue
        chunk = re.match(re.escape(prefix) + r'\.sp\.chunk(\d+)\.', e.id)
        if chunk:
            tile = int(chunk.group(1))
        if e.operation == 'sp_output_dma':
            if not e.prerequisites:
                raise ValueError('missing tile computation')
            last_compute[tile] = e.prerequisites
            continue
        deps = []
        for dep in e.prerequisites:
            out = re.fullmatch(re.escape(prefix) + r'\.sp\.chunk(\d+)\.output', dep)
            deps.append(f'{prefix}.tile{out.group(1)}.counter' if out else dep)
        if e.id == prefix + '.sp.begin':
            e = replace(e, operation='fence', prerequisites=first.prerequisites)
        else:
            e = replace(e, prerequisites=tuple(deps))
        if e.operation in ('sp_input_dma_activation', 'sp_input_dma_sums'):
            e = replace(e, reads=e.reads + (activation,))
        if e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d'):
            e = replace(e, reads=e.reads + weights)
        buckets[tile].append(e)
    result = []
    for e in graph.events:
        match = re.fullmatch(re.escape(prefix) + r'\.tile(\d+)\.compute', e.id)
        if not match:
            result.append(e)
            continue
        tile = int(match.group(1))
        if tile >= chunks or e.operation != 'rsp_tile_compute' or tile not in last_compute:
            raise ValueError('invalid tile command geometry')
        result.extend(buckets[tile])
        result.append(replace(e, operation='fence', prerequisites=last_compute[tile],
                              resources=(), service_ref=None))
    return replace(graph, events=tuple(result), leases=graph.leases + inner.leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + inner.omissions)))


def expand_g3_expert(graph: Graph, prefix: str, *, overlap: bool = False) -> Graph:
    """Expand either queued expert command, preserving the CPU/RSP overlap."""
    if type(overlap) is not bool:
        raise TypeError('overlap must be boolean')
    if not isinstance(graph, Graph) or not isinstance(prefix, str):
        raise TypeError('graph and kernel prefix required')
    if not re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(eg|eu)', prefix):
        raise ValueError('unknown G3 expert GEMV')
    layer = prefix.rsplit('.', 1)[0]
    by_id = {e.id: e for e in graph.events}
    target = prefix + '.execute'
    original = by_id.get(target)
    activation = layer + '.expert_activation@0'
    raw = prefix + '.raw@0'
    if (original is None or original.operation != 'rsp_command_opaque'
            or activation not in original.reads or raw not in original.writes):
        raise ValueError('missing or already expanded expert command')
    inner = (sp_gemv_overlap if overlap else sp_gemv).expand(prefix + '.sp', g3_sim.EXPERT_F, g3_sim.D)
    weights = tuple(x for x in original.reads if x.startswith(('ring', 'cart_stage.')))
    if sum(x.startswith('ring') for x in weights) != 1:
        raise ValueError('missing expert ring ownership')
    output_regions = tuple(x for x in original.writes if x == raw or x.startswith('scratch.kdots@'))
    nested = []
    for e in inner.events:
        if e.id == prefix + '.sp.begin':
            e = replace(e, operation='fence', prerequisites=original.prerequisites,
                        writes=e.writes + tuple(x for x in original.writes if x.startswith('scratch.sp_dmem@')))
        if e.operation in ('sp_input_dma_activation', 'sp_input_dma_sums'):
            e = replace(e, reads=(activation,))
        if e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d'):
            e = replace(e, reads=weights)
        if e.operation == 'sp_output_dma':
            e = replace(e, writes=output_regions)
        nested.append(e)
    done = replace(original, operation='fence', prerequisites=(prefix + '.sp.complete',),
                   resources=(), service_ref=None)
    events = []
    for e in graph.events:
        if e.id == target:
            events.extend(nested)
            events.append(done)
        else:
            events.append(e)
    leases = tuple(replace(l, acquire=prefix + '.sp.begin')
                   if l.acquire == target and l.region == 'scratch.sp_dmem' else l for l in graph.leases)
    return replace(graph, events=tuple(events), leases=leases + inner.leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + inner.omissions)))
