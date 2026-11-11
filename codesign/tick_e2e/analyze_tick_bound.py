"""Reproduce priced-service totals and the scaled-group scope sensitivity."""
import json
from collections import defaultdict
from pathlib import Path

from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .service_catalog import price_graph
from .token_triage import TICKS_PER_MS, diagnose


def main():
    graph = expand_all(compile_g3_reference(), overlap=True)
    profiles = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                    unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                    scaled_group_profile='synthetic-resident')
    pricing = price_graph(graph, **profiles)
    operations = defaultdict(lambda: [0, 0])
    resources = defaultdict(int)
    families = defaultdict(lambda: [0, 0])
    for event in graph.events:
        if event.id not in pricing.prices:
            continue
        ticks = pricing.prices[event.id].value
        operations[event.operation][0] += 1
        operations[event.operation][1] += ticks
        for resource in event.resources:
            resources[resource] += ticks
        if event.operation == 'rsp_scaled_i4_group':
            family = event.id.split('.')[1]
            families[family][0] += 1
            families[family][1] += ticks
    for label, groups in [('operations', operations), ('scaled families', families)]:
        print(label, [(key, count, ticks / TICKS_PER_MS)
                      for key, (count, ticks) in sorted(groups.items())], flush=True)
    print('resources', [(key, ticks / TICKS_PER_MS)
                        for key, ticks in sorted(resources.items())], flush=True)
    bounds = json.loads(Path(__file__).with_name('conservative_bounds.json').read_text())
    graph_ops = {event.operation for event in graph.events if event.service_ref is not None}
    bounds = {key: value for key, value in bounds.items() if key in graph_ops}
    for name, selected in [('all', profiles),
                           ('without_scaled', {**profiles, 'scaled_group_profile': None})]:
        report = diagnose(graph, bounds, pricing_profiles=selected)
        print(name, *(report[key] for key in ('priced_only_replay_ms',
              'conditional_serial_upper_ms', 'priced_events', 'unpriced_events')), flush=True)


if __name__ == '__main__':
    main()
