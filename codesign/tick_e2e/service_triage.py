"""Group G3 services by reusable evidence, without converting proxies to prices.

The only numerical prices are those returned by the strict service catalog.
In particular, total-token validation is not validation of each constituent
service, and the measured SP-DMA *exposure* is not DMA occupancy.
"""
from __future__ import annotations

from collections import defaultdict
from .event_ir import Graph
from .service_catalog import price_graph


def _unpriced_reason(op: str, resources: tuple[str, ...], source: str) -> tuple[str, str]:
    """Return the nearest candidate and the reason it cannot price this event."""
    if op == 'input_pi' and resources == ('pi',):
        return ('PI-v2 raw transfer', '272-byte row can split at 64KiB; chunks and sub-512-byte domain are not represented or validated')
    if 'sp_dma' in resources or op.startswith('sp_'):
        return ('event_sim.sp_dma_term', 'calibrated tile exposure includes overlap and is not an exclusive DMA occupancy')
    if 'rsp' in resources:
        return ('event_sim.g3_sim RSP proxy', 'Ares body cycles or aggregate wall do not establish exclusive physical RSP service for this event')
    if 'sd_usb' in resources:
        return ('event_sim.g3_sim SD_JOB_MS', 'aggregate SD stage is not isolated exclusive multi-resource service')
    if 'g3_sim.py' in source:
        return ('event_sim.g3_sim CPU proxy', 'inclusive scaled CPU stage wall is not isolated service for this operation')
    if op.startswith('cache_'):
        return ('cache operation probe', 'no matched physical exclusive cache price with this source, length, and cache state')
    return ('physical microbenchmark needed', 'no matching isolated physical service with this source and shape')


def group_services(graph: Graph) -> tuple[dict, ...]:
    """Partition every resource event; unpriced groups ranked by event count only.

    Event-count ordering is a coverage heuristic, not a latency ranking. No
    event count is multiplied by an invented duration. Estimates remain null.
    """
    priced = price_graph(graph)
    missing = {item['event_id'] for item in priced.unpriced}
    groups = defaultdict(list)
    for event in graph.events:
        if event.service_ref is None:
            continue
        q = priced.prices.get(event.id)
        if q is None:
            if event.id not in missing:
                raise ValueError('pricing omitted resource event: ' + event.id)
            status, candidate, reason = 'UNPRICED', *_unpriced_reason(event.operation, event.resources, event.source)
            evidence = None
        else:
            # Both catalog entries are analytic fits from measurements, not
            # direct exclusive measurements of the graph event itself.
            status = 'REUSED'
            candidate, reason, evidence = q.source, q.calibration_domain, q.evidence_class
        key = (event.operation, event.resources, event.source, status, candidate, reason, evidence)
        groups[key].append(event.id)
    result = []
    for (operation, resources, source, status, candidate, reason, evidence), ids in groups.items():
        result.append({'operation': operation, 'resources': list(resources), 'source': source,
                       'status': status, 'evidence_class': evidence, 'candidate': candidate,
                       'reason': reason, 'count': len(ids), 'event_ids': sorted(ids),
                       'estimated_total_ticks': (sum(priced.prices[event_id].value for event_id in ids)
                                                 if status != 'UNPRICED' else None)})
    return tuple(sorted(result, key=lambda x: (x['status'] != 'UNPRICED', -x['count'],
                                               x['operation'], x['resources'], x['source'])))


def main() -> None:
    import json
    from .g3_recipe import compile_g3_reference
    graph = compile_g3_reference()
    groups = group_services(graph)
    print(json.dumps({'graph_complete': graph.complete,
                      'ranking': 'unpriced event count only; no unmeasured tick estimates',
                      'unpriced_event_count': sum(g['count'] for g in groups if g['status'] == 'UNPRICED'),
                      'groups': groups}, separators=(',', ':')))


if __name__ == '__main__':
    main()
