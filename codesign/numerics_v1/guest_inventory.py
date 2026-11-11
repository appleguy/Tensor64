#!/usr/bin/env python3
"""Materialize the partial guest token DAG as individually attributable events.

Counts are model events, not instructions, and do not establish guest execution.
Unpriced services and omitted graph regions preclude any wall-time coverage ratio.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.service_catalog import price_graph
from codesign.numerics_v1.tick_inventory import summarize

HERE = Path(__file__).resolve().parent


def generate():
    graph = compile_g3_reference()
    pricing = price_graph(graph)
    summary = summarize(graph, pricing)
    groups = summary['groups']
    index = {(g['operation'], tuple(g['resources']), g['source']): i
             for i, g in enumerate(groups)}
    events = []
    for event in graph.events:
        price = pricing.prices.get(event.id)
        state = 'priced' if price is not None else ('unpriced' if event.service_ref else 'no_service')
        events.append({'id': event.id, 'group': index[(event.operation, event.resources, event.source)],
                       'prerequisites': list(event.prerequisites), 'service_ref': event.service_ref,
                       'size': asdict(event.size) if event.size else None,
                       'reads': list(event.reads), 'writes': list(event.writes),
                       'price_state': state, 'price': asdict(price) if price else None})
    return {'schema': 'tensor64.numerics.guest_dag_inventory.v1',
            'scope': 'partial steady-state G3 Tick token DAG; model events not primitive operations or verified execution',
            'complete': graph.complete, 'omissions': list(graph.omissions),
            'event_count': len(events), 'priced_event_count': len(pricing.prices),
            'unpriced_service_count': len(pricing.unpriced),
            'no_service_count': sum(e['price_state'] == 'no_service' for e in events),
            'wall_time_coverage': None,
            'wall_time_coverage_reason': 'UNAVAILABLE: graph incomplete and service prices missing; concurrent service sums are not token wall time',
            'groups': groups, 'events': events}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = HERE / 'guest_inventory.json'
    output = json.dumps(generate(), separators=(',', ':'), ensure_ascii=False) + '\n'
    if args.check:
        if not path.exists() or path.read_text() != output:
            raise SystemExit(f'{path}: stale; regenerate')
    else:
        path.write_text(output)


if __name__ == '__main__':
    main()
