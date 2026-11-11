"""Group G3 services by reusable evidence, without converting proxies to prices.

The only numerical prices are those returned by the strict service catalog.
In particular, total-token validation is not validation of each constituent
service, and the measured SP-DMA *exposure* is not DMA occupancy.
"""
from __future__ import annotations

from collections import defaultdict
from .event_ir import Graph
from .service_catalog import PI_SOURCE, price_graph, missing_attention_probe


def _unpriced_reason(op: str, resources: tuple[str, ...], source: str) -> tuple[str, str, str | None, str | None]:
    """Return candidate, inapplicability, evidence source and evidence class."""
    if op == 'pi_weight' and resources == ('pi',):
        return ('PI-v2 raw transfer', 'source, size or alignment not in the G3 weight calibration binding', PI_SOURCE, 'ANALYTIC-from-MEASURED-PHYS')
    if op == 'input_pi' and resources == ('pi',):
        return ('PI-v2 raw transfer', '272-byte row can split at 64KiB; chunks and sub-512-byte domain are not represented or validated', PI_SOURCE, 'ANALYTIC-from-MEASURED-PHYS')
    if 'sp_dma' in resources or op.startswith('sp_'):
        return ('event_sim.sp_dma_term', 'calibrated tile exposure includes overlap and is not an exclusive DMA occupancy', 'codesign/event_sim/sp_dma_term.py', 'SIM-TICK-PHYS-CALIBRATED')
    if op == 'rsp_tile_compute' and resources == ('rsp',):
        return ('event_sim.g3_sim RSP body', 'Ares body-only cycles do not establish exclusive physical RSP service', 'codesign/event_sim/g3_sim.py', 'ARES-BODY-ONLY')
    if op == 'rsp_command_opaque' and resources == ('rsp',) and 'x5v6_main.c:rsp_gemv' in source:
        return ('event_sim.g3_sim RSP body', 'Ares body-only cycles exclude command setup and DMA and cannot price an opaque command', 'codesign/event_sim/g3_sim.py', 'ARES-BODY-ONLY')
    if 'rsp' in resources:
        return ('physical RSP probe needed', 'no matching exclusive physical service for this RSP operation; GEMV body cycles do not cover its control or command work', None, None)
    if 'sd_usb' in resources:
        return ('event_sim.g3_sim SD_JOB_MS', 'aggregate SD stage is not isolated exclusive multi-resource service', 'codesign/event_sim/g3_sim.py', 'AGGREGATE-PHYS-STAGE')
    if 'g3_sim.py' in source:
        return ('event_sim.g3_sim CPU proxy', 'inclusive scaled CPU stage wall is not isolated service for this operation', 'codesign/event_sim/g3_sim.py', 'INCLUSIVE-PHYS-WALL-PROXY')
    if op.startswith('cache_'):
        return ('cache operation probe', 'no matched physical exclusive cache price with this source, length, and cache state', None, None)
    return ('physical microbenchmark needed', 'no matching isolated physical service with this source and shape', None, None)


def group_services(graph: Graph, *, cache_profile: str | None = None,
                   tile_profile: str | None = None, unpack_profile: str | None = None, wb_profile: str | None = None) -> tuple[dict, ...]:
    """Partition every resource event; unpriced groups ranked by event count only.

    Event-count ordering is a coverage heuristic, not a latency ranking. No
    event count is multiplied by an invented duration. Estimates remain null.
    """
    priced = price_graph(graph, cache_profile=cache_profile, tile_profile=tile_profile, unpack_profile=unpack_profile, wb_profile=wb_profile)
    missing = {item['event_id'] for item in priced.unpriced}
    groups = defaultdict(list)
    for event in graph.events:
        if event.service_ref is None:
            continue
        q = priced.prices.get(event.id)
        if q is None:
            if event.id not in missing:
                raise ValueError('pricing omitted resource event: ' + event.id)
            status = 'UNPRICED'
            probe = missing_attention_probe(event)
            if probe:
                candidate, reason, candidate_source, candidate_evidence = probe[0], probe[1], None, None
            else:
                candidate, reason, candidate_source, candidate_evidence = _unpriced_reason(event.operation, event.resources, event.source)
            evidence, uncertainty = None, None
        else:
            # Both catalog entries are analytic fits from measurements, not
            # direct exclusive measurements of the graph event itself.
            status = 'REUSED'
            candidate, reason, evidence = q.source, q.calibration_domain, q.evidence_class
            candidate_source, candidate_evidence, uncertainty = q.source, q.evidence_class, q.uncertainty
        key = (event.operation, event.resources, event.source, status, candidate, reason, evidence,
               candidate_source, candidate_evidence, uncertainty)
        groups[key].append(event.id)
    result = []
    for (operation, resources, source, status, candidate, reason, evidence, candidate_source, candidate_evidence, uncertainty), ids in groups.items():
        result.append({'operation': operation, 'resources': list(resources), 'source': source,
                       'status': status, 'evidence_class': evidence, 'candidate': candidate,
                       'candidate_source': candidate_source, 'candidate_evidence_class': candidate_evidence,
                       'price_uncertainty': uncertainty, 'probe_required': status == 'UNPRICED',
                       'reason': reason, 'count': len(ids), 'event_ids': sorted(ids),
                       'estimated_total_ticks': (sum(priced.prices[event_id].value for event_id in ids)
                                                 if status != 'UNPRICED' else None)})
    return tuple(sorted(result, key=lambda x: (x['status'] != 'UNPRICED', -x['count'],
                                               x['operation'], x['resources'], x['source'])))



def unpriced_source_families(groups: tuple[dict, ...]) -> tuple[dict, ...]:
    """Group missing events by source family, not by a presumed shared kernel.

    Simulation-only sources are separated by operation because they do not
    identify a concrete implementation. A source family may still require
    multiple probes; the count is coverage potential, not expected latency.
    """
    families = {}
    for group in groups:
        if group['status'] != 'UNPRICED':
            continue
        source = group['source']
        simulated = source.startswith('codesign/event_sim/')
        key = (source, group['operation'] if simulated else None)
        family = families.setdefault(key, {'source': source, 'simulation_operation': key[1],
                                            'event_count': 0, 'group_count': 0, 'operations': []})
        family['event_count'] += group['count']
        family['group_count'] += 1
        family['operations'].append({'operation': group['operation'],
                                     'resources': group['resources'], 'count': group['count'],
                                     'reason': group['reason']})
    return tuple(sorted(families.values(), key=lambda x: (-x['event_count'], x['source'],
                                                          x['simulation_operation'] or '')))


def main() -> None:
    import argparse
    import json
    from .g3_recipe import compile_g3_reference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', action='store_true', help='omit individual event IDs')
    parser.add_argument('--families', action='store_true', help='aggregate unpriced groups by source family')
    parser.add_argument('--cache-profile', choices=('cold-traced', 'hot-traced'))
    parser.add_argument('--tile-profile', choices=('synthetic-cold',))
    parser.add_argument('--unpack-profile', choices=('synthetic-cold',))
    parser.add_argument('--wb-profile', choices=('clean-traced', 'dirty-traced'))
    args = parser.parse_args()
    graph = compile_g3_reference()
    groups = group_services(graph, cache_profile=args.cache_profile, tile_profile=args.tile_profile, unpack_profile=args.unpack_profile, wb_profile=args.wb_profile)
    families = unpriced_source_families(groups) if args.families else None
    if args.summary:
        groups = tuple({k: v for k, v in group.items() if k != 'event_ids'} for group in groups)
    print(json.dumps({'graph_complete': graph.complete,
                      'cache_profile': args.cache_profile, 'tile_profile': args.tile_profile, 'unpack_profile': args.unpack_profile, 'wb_profile': args.wb_profile,
                      'ranking': 'unpriced event count only; no unmeasured tick estimates',
                      'unpriced_event_count': sum(g['count'] for g in groups if g['status'] == 'UNPRICED'),
                      'groups': groups if not args.families else None,
                      'unpriced_source_families': families}, separators=(',', ':')))


if __name__ == '__main__':
    main()
