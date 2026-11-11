"""Explicit cart-to-RDRAM staging for a selected placement scenario.

This is a caller-selected cart scenario, not a claim that the pinned guest's
resident head is cart-backed. The caller supplies source-backed transfer size,
consumer set and a final-consumer fence. Resource services remain unpriced.
"""
from dataclasses import replace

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
    # Issue after the first consumer's original prerequisites. Every consumer
    # waits for invalidate; Graph validation proves the declared release is
    # downstream of all accesses (including the other consumers).
    deps = by[consumers[0]].prerequisites
    ref = prefix + '@0'
    prep = Event(ids[0], 'cache_writeback_invalidate', deps, ('cpu',), source,
                 ids[0], reads=(ref,))
    dma = Event(ids[1], 'cart_stage_pi', (ids[0],), ('pi',), source, ids[1],
                Quantity(size, 'byte', 'SOURCE-CODE', source), writes=(ref,))
    invalidate = Event(ids[2], 'cache_invalidate', (ids[1],), ('cpu',), source,
                       ids[2], reads=(ref,))
    events = []
    for e in graph.events:
        if e.id in consumers:
            e = replace(e, prerequisites=e.prerequisites + (ids[2],), reads=e.reads + (ref,))
        events.append(e)
    events.extend((prep, dma, invalidate))
    lease = Lease(prefix, 0, ids[0], release)
    return replace(graph, events=tuple(events), leases=graph.leases + (lease,), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'cart placement scenario and transfer service not certified against guest',
                   ))))
