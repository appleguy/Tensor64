"""Optional successful synchronous eight-sector SD job refinement.

This retains the baseline's chosen handoff order; it does not model alternate
poll points, failures, BRAM, or the internal cart protocol.  Each cart read
is deliberately opaque and unpriced rather than a fabricated PI timing.
"""
from dataclasses import replace

from .event_ir import Event, Graph
from .inventory import Quantity

SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:sd_run_job'
SECTOR_BYTES = 512
LOOKUPS = 8


def expand_sd_job(graph: Graph) -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    by = {event.id: event for event in graph.events}
    old = by.get('token.sd_usb')
    if (old is None or old.operation != 'sd_usb' or old.size is None
            or old.size.value != LOOKUPS * SECTOR_BYTES
            or any(f'token.sd_read{i}' in by for i in range(LOOKUPS))):
        raise ValueError('expected unexpanded eight-sector SD job')
    previous = old.prerequisites
    reads = []
    for i in range(LOOKUPS):
        key = f'token.sd_read{i}'
        reads.append(Event(key, 'sd_sector_read_opaque', previous, old.resources,
                           SOURCE, 'g3.sd_sector_read',
                           Quantity(SECTOR_BYTES, 'byte', 'SOURCE-CODE', SOURCE)))
        previous = (key,)
    invalidate = Event('token.sd_cache_invalidate', 'sd_cache_invalidate', previous,
                       ('cpu',), SOURCE, 'g3.sd_cache_invalidate',
                       Quantity(LOOKUPS * SECTOR_BYTES, 'byte', 'SOURCE-CODE', SOURCE))
    fence = replace(old, operation='fence', prerequisites=(invalidate.id,),
                    resources=(), service_ref=None, size=None)
    return replace(graph, events=tuple(fence if e.id == old.id else e for e in graph.events)
                   + tuple(reads) + (invalidate,), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'SD cart read internals, failures and policy alternatives',
                       'SD buffer lifetime and chain/IRQ handoff certification',
                   ))))
