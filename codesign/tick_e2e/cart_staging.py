"""Explicit cart-to-RDRAM staging for a selected placement scenario.

This is a caller-selected cart scenario, not a claim that the pinned guest's
resident head is cart-backed. The caller supplies source-backed transfer size,
consumer set and a final-consumer fence. Resource services remain unpriced.
"""
from dataclasses import replace
import re

from .event_ir import Event, Graph, Lease
from .inventory import Quantity


def stage(graph: Graph, *, name: str, consumers: tuple[str, ...], release: str,
          size: int, source: str) -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    if (not isinstance(name, str) or not name.strip() or not isinstance(source, str) or not source.strip()
            or type(size) is not int or size <= 0 or not isinstance(consumers, tuple) or not consumers
            or any(not isinstance(x, str) or not x for x in consumers)
            or len(set(consumers)) != len(consumers) or not isinstance(release, str)):
        raise ValueError('invalid staging contract')
    by = {e.id: e for e in graph.events}
    if any(c not in by for c in consumers) or release not in by:
        raise ValueError('unknown staging consumer or release')
    if any(by[c].alt_group is not None for c in consumers):
        raise ValueError('alternative consumer requires explicit scenario selection')
    prefix = 'cart_stage.' + name
    ids = tuple(prefix + '.' + x for x in ('prepare', 'transfer', 'invalidate'))
    if any(x in by for x in ids) or any(l.region == prefix for l in graph.leases):
        raise ValueError('duplicate staging name')
    # An expanded GEMV's execute is a completion fence, not the first read.
    # Gate its SP begin and annotate the actual weight/scales DMA accesses.
    gates = {}
    dma_readers = set()
    for consumer in consumers:
        tiled = re.fullmatch(r'(p\d+\.(?:wg|wu))\.tile(\d+)\.compute', consumer)
        if tiled and tiled.group(2) != '0':
            raise ValueError('select tile0 for whole-command staging')
        command_prefix = tiled.group(1) if tiled else consumer[:-len('.execute')] if consumer.endswith('.execute') else None
        begin = command_prefix + '.sp.begin' if command_prefix else None
        if begin and begin not in by and any(e.id.startswith(consumer + '.sp.') for e in graph.events):
            raise ValueError('unsupported expanded consumer; select actual DMA readers explicitly')
        gate = begin if begin in by else consumer
        gates[consumer] = gate
        if gate != consumer:
            stem = command_prefix + '.sp.'
            readers = {e.id for e in graph.events if e.id.startswith(stem) and e.operation in
                       ('sp_input_dma_weight', 'sp_input_dma_scales_2d')}
            if not readers:
                raise ValueError('expanded consumer missing weight DMA')
            dma_readers.update(readers)
    # Graph validation proves the declared release follows every access.
    deps = by[gates[consumers[0]]].prerequisites
    ref = prefix + '@0'
    prep = Event(ids[0], 'cache_writeback_invalidate', deps, ('cpu',), source,
                 ids[0], reads=(ref,))
    dma = Event(ids[1], 'cart_stage_pi', (ids[0],), ('pi',), source, ids[1],
                Quantity(size, 'byte', 'SOURCE-CODE', source), writes=(ref,))
    invalidate = Event(ids[2], 'cache_invalidate', (ids[1],), ('cpu',), source,
                       ids[2], reads=(ref,))
    events = []
    for e in graph.events:
        if e.id in gates.values():
            e = replace(e, prerequisites=e.prerequisites + (ids[2],))
        if e.id in consumers or e.id in dma_readers:
            e = replace(e, reads=e.reads + (ref,))
        events.append(e)
    events.extend((prep, dma, invalidate))
    lease = Lease(prefix, 0, ids[0], release)
    return replace(graph, events=tuple(events), leases=graph.leases + (lease,), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'cart placement scenario and transfer service not certified against guest',
                   ))))


def stage_resident(graph: Graph, *, asset: str, size: int, source: str) -> Graph:
    """Replace a resident setup witness with a hypothetical cart load.

    The transfer writes the existing resident allocation, rather than inventing
    a second scratch buffer. This models setup before its token consumers; it
    does not assert that the guest uses this placement or certify its cost.
    """
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    from .resident_assets import ASSET_EXTENTS
    if (not isinstance(asset, str) or asset not in ASSET_EXTENTS or type(size) is not int or size <= 0
            or not isinstance(source, str) or not source.strip()):
        raise ValueError('invalid resident staging contract')
    expected, extent_source = ASSET_EXTENTS[asset]
    if size != expected:
        raise ValueError('resident staging size does not match source asset extent')
    region = 'resident.' + asset
    leases = [l for l in graph.leases if l.region == region]
    if len(leases) != 1:
        raise ValueError('expected a single resident asset lease')
    lease = leases[0]
    by = {e.id: e for e in graph.events}
    old = by[lease.acquire]
    if old.operation != 'external_input' or old.resources or old.reads or old.writes:
        raise ValueError('expected an unstaged resident setup witness')
    prefix = 'cart_stage.resident_' + asset
    ids = tuple(prefix + '.' + part for part in ('prepare', 'transfer', 'invalidate'))
    if any(key in by for key in ids):
        raise ValueError('duplicate resident staging')
    ref = f'{region}@{lease.generation}'
    prep = Event(ids[0], 'cache_writeback_invalidate', old.prerequisites, ('cpu',), source,
                 ids[0], reads=(ref,))
    dma = Event(ids[1], 'cart_stage_pi', (ids[0],), ('pi',), source, ids[1],
                Quantity(size, 'byte', 'SOURCE-CODE', extent_source), writes=(ref,))
    inv = Event(ids[2], 'cache_invalidate', (ids[1],), ('cpu',), source, ids[2], reads=(ref,))
    ready = replace(old, operation='fence', prerequisites=(inv.id,))
    return replace(graph, events=tuple(ready if e.id == old.id else e for e in graph.events)
                   + (prep, dma, inv),
                   leases=tuple(replace(l, acquire=prep.id) if l == lease else l for l in graph.leases),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'cart placement scenario and transfer service not certified against guest',
                   ))))
