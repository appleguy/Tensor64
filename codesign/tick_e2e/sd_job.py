"""Optional successful synchronous eight-sector SD job refinement.

This retains the baseline's successful pending-job handoff order; it does not
model alternate poll points, failures, BRAM, or the internal cart protocol.  Each cart read
is deliberately opaque and unpriced rather than a fabricated PI timing. The
synchronous call conservatively occupies CPU as well as the existing PI/SD
resources; exclusive subservice and transport overlap are not claimed.
"""
from dataclasses import replace

from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:sd_run_job'
SERVICE_SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:sd_service,sd_token_start'
LOOKUP_SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:sd_compute_lbas,sd_token_start'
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
    consumer = by.get('token.engram_cpu')
    final_consumer = by.get('token.engram_apply')
    if consumer is None or final_consumer is None or any(l.region.startswith('sd.row') for l in graph.leases):
        raise ValueError('expected unowned SD rows and Engram consumer')
    if old.resources != ('pi', 'sd_usb'):
        raise ValueError('expected baseline PI and SD ownership')
    refs = tuple(f'sd.row{i}@0' for i in range(LOOKUPS))
    # sd_token_start computes the lookup addresses before e_step calls the
    # input callback; on a miss the callback subsequently quiesces the chain.
    quiesce = by.get('token.input_chain_quiesce') or by.get('token.input_polled_idle_check')
    lookup_deps = quiesce.prerequisites if quiesce else old.prerequisites
    lookup = Event('token.sd_compute_lbas', 'sd_compute_lbas', lookup_deps,
                   ('cpu',), LOOKUP_SOURCE, 'g3.sd_compute_lbas')
    changed = {}
    if quiesce:
        changed[quiesce.id] = replace(quiesce, prerequisites=(lookup.id,))
        previous = old.prerequisites
    else:
        previous = (lookup.id,)
    cached = by.get('token.input_cached_row')
    if cached:
        changed[cached.id] = replace(cached, prerequisites=cached.prerequisites + (lookup.id,))
        # A pending deferred job is serviced only after the input callback
        # returns; on a hit, decoding is inside that callback.
        if 'token.input_decode' not in by:
            raise ValueError('cache hit missing input decode')
        previous = previous + (('token.input_priority_release' if 'token.input_priority_release' in by
                                else 'token.input_decode'),)
    start = Event('token.sd_job_begin', 'sd_job_begin', previous, ('cpu',), SOURCE,
                  'g3.sd_job_begin')
    previous = (start.id,)
    reads = []
    for i in range(LOOKUPS):
        # The loop traces and snapshots CP0 before and after each blocking
        # call, and checks its return value before advancing to the next row.
        prepare = f'token.sd_read_prepare{i}'
        key = f'token.sd_read{i}'
        finish = f'token.sd_read_finish{i}'
        reads.append(Event(prepare, 'sd_read_prepare', previous, ('cpu',),
                           SOURCE, 'g3.sd_read_prepare'))
        reads.append(Event(key, 'sd_sector_read_opaque', (prepare,), old.resources + ('cpu',),
                           SOURCE, 'g3.sd_sector_read',
                           Quantity(SECTOR_BYTES, 'byte', 'SOURCE-CODE', SOURCE), writes=(refs[i],)))
        reads.append(Event(finish, 'sd_read_finish', (key,), ('cpu',),
                           SOURCE, 'g3.sd_read_finish'))
        previous = (finish,)
    invalidate = Event('token.sd_cache_invalidate', 'sd_cache_invalidate', previous,
                       ('cpu',), SOURCE, 'g3.sd_cache_invalidate',
                       Quantity(LOOKUPS * SECTOR_BYTES, 'byte', 'SOURCE-CODE', SOURCE), reads=refs)
    end = Event('token.sd_job_end', 'sd_job_end', (invalidate.id,), ('cpu',), SOURCE,
                'g3.sd_job_end')
    release = Event('token.sd_release_poll', 'sd_release_poll', (end.id,), ('cpu',),
                    SERVICE_SOURCE, 'g3.sd_release_poll')
    fence = replace(old, operation='fence', prerequisites=(release.id,),
                    resources=(), service_ref=None, size=None)
    consumer = replace(consumer, reads=consumer.reads + refs)
    # Timed real-Engram runs also snapshot the SD rows after projection.
    final_consumer = replace(final_consumer, reads=final_consumer.reads + refs)
    replacements = {old.id: fence, consumer.id: consumer, final_consumer.id: final_consumer, **changed}
    leases = tuple(Lease(f'sd.row{i}', 0, f'token.sd_read{i}', final_consumer.id)
                   for i in range(LOOKUPS))
    return replace(graph, events=tuple(replacements.get(e.id, e) for e in graph.events)
                   + (lookup, start) + tuple(reads) + (invalidate, end, release), leases=graph.leases + leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'SD cart read internals, CPU/PI exclusive service decomposition, failures and policy alternatives',
                       'SD buffer cross-token reuse and chain/IRQ handoff certification',
                   ))))
