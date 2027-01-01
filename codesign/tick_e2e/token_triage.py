"""Replay a priced/unpriced token diagnostic without certifying an incomplete graph.

Zero-duration unpriced services are a diagnostic assumption, not prices. Optional
per-operation bounds must be supplied with their evidence and are conditional
on both that evidence and graph coverage; no physical upper bound is inferred.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

from .event_ir import Graph
from .g3_recipe import compile_g3_reference
from .inventory import Quantity
from .replay import replay
from .service_catalog import (price_graph, CACHE_RECORD, ATTENTION_CACHE_RECORD,
                              WB_RECORD, UNPACK_RECORD, TILE_EPI_RECORD, SCALED_GROUP_RECORD,
                              WHOLE_NUMERICS_RECORD, TILE_COUNTER_RECORD, DMA_OCCUPANCY_RECORD)

TICKS_PER_MS = 46875
MEASURED_MS = 777.092261


def diagnose(graph: Graph, bounds: dict | None = None, *, pricing_profiles: dict | None = None,
             spans_out: list | None = None, fast_pi: bool = False) -> dict:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    if bounds is None:
        bounds = {}
    if not isinstance(bounds, dict):
        raise TypeError('bounds must be an object indexed by operation')
    for op, bound in bounds.items():
        if (not isinstance(op, str) or not op or not isinstance(bound, dict)
                or set(bound) != {'ticks', 'source'} or type(bound['ticks']) is not int
                or bound['ticks'] < 0 or not isinstance(bound['source'], str) or not bound['source'].strip()):
            raise ValueError('each bound needs nonnegative integral ticks and a source')
    operations = {event.operation for event in graph.events if event.service_ref is not None}
    unknown_bounds = set(bounds) - operations
    if unknown_bounds:
        raise ValueError('bounds reference unknown operations: ' + ', '.join(sorted(unknown_bounds)))
    pricing = price_graph(graph, **(pricing_profiles or {}))
    groups = defaultdict(lambda: {'priced': 0, 'unpriced': 0})
    source_groups = defaultdict(lambda: {'priced': 0, 'unpriced': 0})
    diagnostic_prices = dict(pricing.prices)
    if fast_pi:
        from codesign import pwd0
        from .analyze_path_2toks import PI_SETUP, PI_SLOPE, ceil
        from fractions import Fraction
        for event in graph.events:
            if event.operation == 'pi_weight' and event.id in diagnostic_prices:
                diagnostic_prices[event.id] = Quantity(
                    ceil(PI_SETUP + PI_SLOPE * (Fraction(5, 6) if pwd0.replaying('pwd4') else 1) * event.size.value),
                    'cp0_tick', 'MODELED-SENSITIVITY', 'cartridge bus: ' + pwd0.source('pwd4'))
    missing_ops = set()
    upper_ticks = 0
    for event in graph.events:
        if event.service_ref is None:
            continue
        if event.id in pricing.prices:
            groups[event.operation]['priced'] += 1
            source_groups[(event.operation, event.source, event.resources)]['priced'] += 1
            upper_ticks += pricing.prices[event.id].value
        else:
            groups[event.operation]['unpriced'] += 1
            source_groups[(event.operation, event.source, event.resources)]['unpriced'] += 1
            diagnostic_prices[event.id] = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION',
                                                    'token_triage:unpriced_zero')
            bound = bounds.get(event.operation)
            if bound is None:
                missing_ops.add(event.operation)
            else:
                upper_ticks += bound['ticks']
    # The real replay refuses incomplete graphs and unpriced services. The
    # copy below is deliberately scoped to this labeled diagnostic, preserving
    # the omissions in the result rather than asserting production readiness.
    diagnostic_graph = replace(graph, complete=True, omissions=()) if not graph.complete else graph
    spans = replay(diagnostic_graph, {}, event_prices=diagnostic_prices)
    if spans_out is not None:
        spans_out.extend(spans)
    elapsed = max((span.end for span in spans), default=0)
    return {'graph_complete': graph.complete, 'omissions': list(graph.omissions),
            'reference_ms': MEASURED_MS, 'events': len(graph.events),
            'pricing_profiles': pricing_profiles or {},
            'priced_events': len(pricing.prices), 'unpriced_events': len(pricing.unpriced),
            'zero_service_events': sum(event.service_ref is None for event in graph.events),
            'groups': dict(sorted(groups.items())),
            'source_groups': [dict(operation=op, source=source, resources=list(resources), **counts)
                              for (op, source, resources), counts in sorted(source_groups.items())],
            'priced_only_replay_ms': elapsed / TICKS_PER_MS,
            'priced_only_gap_to_reference_ms': elapsed / TICKS_PER_MS - MEASURED_MS,
            'priced_only_warning': 'unpriced events set to zero for diagnostic replay; fitted prices and incomplete coverage prevent a certified lower bound',
            'conditional_serial_upper_ms': None if missing_ops else upper_ticks / TICKS_PER_MS,
            'conditional_serial_upper_gap_ms': None if missing_ops else upper_ticks / TICKS_PER_MS - MEASURED_MS,
            'upper_warning': 'not a full-token bound unless the graph is complete, prices and supplied bounds are valid upper bounds, and all relevant waits are represented',
            'missing_bound_operations': sorted(missing_ops), 'supplied_bounds': bounds}


def result_group_errors() -> dict:
    from . import group_pricing as g
    return {'cache_invalidate_x5t_on': max(g.CACHE_INV['models'][m]['max_relative_error'] for m in ('1:0', '1:1')),
            'attention_cache_invalidate_x5t_on': max(g.ATTN_INV['models'][m]['max_relative_error'] for m in ('1:0', '1:1')),
            'cache_writeback_x5t_on': max(g.WB['models'][m]['max_relative_error'] for m in ('1:0', '1:1')),
            'unpack_dots': g.UNPACK['max_relative_error'],
            'swiglu_max_abs_ticks': g.NUMERICS['cases']['swiglu']['max_heldout_absolute_error_ticks']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', action='store_true', help='expand supported SP kernel classes')
    parser.add_argument('--overlap', action='store_true', help='model source-order SP DMA overlap (requires --expanded)')
    parser.add_argument('--require-bounds', action='store_true',
                        help='fail if graph completeness or conditional upper bounds are missing')
    parser.add_argument('--bounds', help='JSON file mapping operation to {ticks, source}; caller asserts conditional bounds')
    parser.add_argument('--conservative', action='store_true',
                        help='load labeled conservative bounds from physical evidence')
    parser.add_argument('--dma-profile', choices=('pi_idle_lower', 'pi_stream_lower', 'pi_idle_upper', 'pi_stream_upper'), default='pi_idle_lower', help='conditional CPU-polled DMA scenario (with --conservative)')
    parser.add_argument('--group-profile', choices=('lower', 'upper'),
                        help='opt-in size-based prices for SP DMA and CPU/cache groups (with --conservative)')
    parser.add_argument('--numerics-profile', choices=('synthetic-warm', 'synthetic-pi-idle', 'synthetic-pi-stream'), default='synthetic-warm')
    args = parser.parse_args()
    if args.overlap and not args.expanded:
        parser.error('--overlap requires --expanded')
    graph = compile_g3_reference()
    if args.expanded:
        from .full_expansion import expand_all
        graph = expand_all(graph, overlap=args.overlap)
    bounds = None
    if args.bounds:
        with open(args.bounds) as stream:
            bounds = json.load(stream)
    elif args.conservative:
        bounds_path = Path(__file__).parent / 'conservative_bounds.json'
        with bounds_path.open() as stream:
            all_bounds = json.load(stream)
        operations = {event.operation for event in graph.events if event.service_ref is not None}
        bounds = {k: v for k, v in all_bounds.items() if k in operations}
    profiles = (dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                     unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                     scaled_group_profile='synthetic-resident', numerics_profile=args.numerics_profile,
                     dma_profile=args.dma_profile, attention_chunk_profile='in-situ-dp')
                if args.conservative else None)
    if profiles and args.group_profile:
        profiles['group_profile'] = args.group_profile
    result = diagnose(graph, bounds, pricing_profiles=profiles)
    if profiles and args.group_profile:
        from . import group_pricing
        result['group_pricing_heldout'] = {
            'sp_dma_leave_one_size_out_max_relative_error': {
                d: max(x['relative_error'] for x in group_pricing.sp_dma_leave_one_size_out(d))
                for d in ('to_dmem', 'from_dmem')},
            'cache_unpack_max_relative_error': result_group_errors(),
            'console_probe_leave_one_shape_out': group_pricing.probe_heldout()}
    if profiles:
        result['dma_heldout_half_max_busy_median_difference_ticks'] = max(
            abs(x['heldout_half_median_lower_ticks'] - x['median_busy_lower_ticks'])
            for x in DMA_OCCUPANCY_RECORD['occupancy'])
        result['dma_scope'] = DMA_OCCUPANCY_RECORD['scope']
        result['whole_numerics_heldout_max_absolute_error_ticks'] = {k: v['max_heldout_absolute_error_ticks'] for k, v in WHOLE_NUMERICS_RECORD['cases'].items()}
        result['tile_counter_heldout_max_absolute_error_ticks'] = TILE_COUNTER_RECORD['max_heldout_absolute_error_ticks']
        result['scaled_group_heldout_max_absolute_error_ticks'] = SCALED_GROUP_RECORD['max_heldout_absolute_error_ticks']
        result['pricing_heldout_max_relative_error'] = {
            'rsp_scaled_i4_group': max(x['absolute_error_ticks'] / x['measured_delta_ticks']
                                       for x in SCALED_GROUP_RECORD['heldout']),
            'tile_cache_invalidate': CACHE_RECORD['models']['1:1']['max_relative_error'],
            'attention_cache_invalidate': ATTENTION_CACHE_RECORD['models']['1:1']['max_relative_error'],
            'attention_cache_writeback': WB_RECORD['models']['1:1']['max_relative_error'],
            'tile_epilogue': TILE_EPI_RECORD['max_relative_error'],
            'attention_unpack': UNPACK_RECORD['max_relative_error'],
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.require_bounds and (not result['graph_complete'] or result['conditional_serial_upper_ms'] is None):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
