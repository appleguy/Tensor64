"""Track source-declared resident matrices through their token consumers.

Setup loading is outside the token; an external setup witness is not a cart
transfer or a claim that a proposed placement is available. Source-known
logical extents do not certify allocation placement or cross-token residency.
"""
from dataclasses import replace

from .event_ir import Event, Graph, Lease

# Full logical code + scale extents in the pinned guest layouts.
ROUTER_BYTES = 208896  # validate_export.py pinned g3_router.bin extent
HEAD_LAYOUT = 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:G3_AC,G3_AS,G3_BC,G3_BS'
ENGRAM_LAYOUT = 'benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h:X5R_KV_BYTES'
ASSET_EXTENTS = {
    'head_a': (128 * 512 // 2 + 128 * 512 // 256, HEAD_LAYOUT),
    'head_b': (16384 * 128 // 2 + 16384 * 128 // 256, HEAD_LAYOUT),
    'engram': (1024 * 512 // 2 + 1024 * 512 // 256, ENGRAM_LAYOUT),
}

ASSETS = (
    ('head_a', 'token.rank_a', 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup'),
    ('head_b', 'token.rank_b', 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup'),
    ('engram', 'token.engram_projection', 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:main'),
)


def attach(graph: Graph) -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    by = {e.id: e for e in graph.events}
    extra = []
    leases = []
    for name, prefix, source in ASSETS:
        region = 'resident.' + name
        witness = 'token.asset_ready.' + name
        end = prefix + '.execute'
        if (witness in by or end not in by or any(l.region == region for l in graph.leases)):
            raise ValueError('expected unannotated G3 resident assets')
        ref = region + '@0'
        start = prefix + '.sp.begin' if prefix + '.sp.begin' in by else end
        setup = Event(witness, 'external_input', (), (), source)
        extra.append(setup)
        by[start] = replace(by[start], prerequisites=by[start].prerequisites + (witness,))
        by[end] = replace(by[end], reads=by[end].reads + (ref,))
        for event in graph.events:
            if event.id.startswith(prefix + '.sp.') and event.operation in (
                    'sp_input_dma_weight', 'sp_input_dma_scales_2d'):
                current = by[event.id]
                by[event.id] = replace(current, reads=current.reads + (ref,))
        leases.append(Lease(region, 0, witness, end))
    norms = 'resident.engram_norms'
    norm_witness = 'token.asset_ready.engram_norms'
    norm_consumer = 'token.engram_apply'
    if norm_witness in by or norm_consumer not in by or any(l.region == norms for l in graph.leases):
        raise ValueError('expected unannotated Engram norms')
    extra.append(Event(norm_witness, 'external_input', (), (),
                       'benchmarks/n64/heldout_x5_v6/x5v6_main.c:main'))
    event = by[norm_consumer]
    by[norm_consumer] = replace(event, prerequisites=event.prerequisites + (norm_witness,),
                                reads=event.reads + (norms + '@0',))
    leases.append(Lease(norms, 0, norm_witness, norm_consumer))
    # The trained router blob is CPU-read by both the optional first-token
    # initialization and the recurrent next-token route calculation.
    region = 'resident.router'
    witness = 'token.asset_ready.router'
    end = 'token.router_next'
    if witness in by or end not in by or any(l.region == region for l in graph.leases):
        raise ValueError('expected unannotated trained router asset')
    source = 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup'
    extra.append(Event(witness, 'external_input', (), (), source))
    for name in ('token.initial_router', end):
        if name in by:
            event = by[name]
            by[name] = replace(event, prerequisites=event.prerequisites + (witness,),
                               reads=event.reads + (region + '@0',))
    leases.append(Lease(region, 0, witness, end))
    return replace(graph, events=tuple(by[e.id] for e in graph.events) + tuple(extra),
                   leases=graph.leases + tuple(leases), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'resident asset setup, placement and cross-token residency certification',
                   ))))
