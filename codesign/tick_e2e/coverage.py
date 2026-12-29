"""Count event classes and distinct transfers represented by planner choices."""
from collections import Counter
import argparse
import json

from .event_ir import Graph
from .g3_recipe import compile_g3_reference


def traffic_partition(rows, totals):
    """Reconcile disjoint physical counters, separately for each transport.

    An issuer runs the transfer. A chooser determines how it will be issued.
    Neither proves the other, or that a particular address was observed.
    Callers must partition overlapping device counters before submitting rows.
    """
    def counts(row):
        c, n = row['calls'], row['bytes']
        if (type(c) is not int or type(n) is not int or
                c < 0 or n < c or (c == 0 and n)):
            raise ValueError('invalid transfer count or size')
        return Counter(calls=c, bytes=n)

    summary = {name: dict(total=dict(counts(t)), issuer={}, chooser={})
               for name, t in totals.items()}
    seen = set()
    for row in rows:
        key = (row['rail'], row['id'])
        if key in seen or key[0] not in summary:
            raise ValueError(f'duplicate group or unknown rail: {key}')
        seen.add(key)
        amount = counts(row)
        for dimension in ('issuer', 'chooser'):
            label = row[dimension]
            if not isinstance(label, str) or not label:
                raise ValueError('label missing, use unknown if unresolved')
            summary[key[0]][dimension].setdefault(label, Counter()).update(amount)
    for rail, stats in summary.items():
        for dimension in ('issuer', 'chooser'):
            actual = Counter()
            for value in stats[dimension].values():
                actual.update(value)
            if actual != Counter(stats['total']):
                raise ValueError(f'{rail} {dimension}: totals do not reconcile')
    return summary


def transfer_coverage(demand, decisions):
    """Reconcile independent witnesses by transfer, never by adding percentages.

    The adapter supplies unique request identities (including the occurrence for
    repeated reads). A transfer can be both scheduled and placed. Each subtotal
    counts it once and the union still counts it once.
    """
    sizes = {}
    for key, size in demand:
        if key in sizes or type(size) is not int or size <= 0:
            raise ValueError(f"invalid or duplicate transfer {key!r}")
        sizes[key] = size

    def measure(keys):
        return dict(calls=len(keys), bytes=sum(sizes[k] for k in keys))

    counted = set()
    groups = {}
    for name, keys in decisions.items():
        seen = set()
        for key in keys:
            if key not in sizes or key in seen:
                raise ValueError(f"{name}: unknown or duplicate transfer {key!r}")
            seen.add(key)
        counted.update(seen)
        groups[name] = measure(seen)
    return dict(total=measure(sizes), groups=groups, covered=measure(counted),
                remaining=measure(sizes.keys() - counted))


def summarize(graph: Graph) -> dict:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    return {'complete': graph.complete, 'events': len(graph.events),
            'operations': dict(sorted(Counter(e.operation for e in graph.events).items())),
            'resources': dict(sorted(Counter(r for e in graph.events for r in e.resources).items())),
            'opaque_events': sum('opaque' in e.operation for e in graph.events),
            'service_events': sum(e.service_ref is not None for e in graph.events),
            'service_bindings': dict(sorted(Counter(e.service_ref for e in graph.events if e.service_ref).items())),
            'leases': len(graph.leases),
            'lease_regions': dict(sorted(Counter(l.region for l in graph.leases).items())),
            'omissions': list(graph.omissions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', action='store_true', help='expand all supported SP kernel classes')
    parser.add_argument('--overlap', action='store_true', help='show source-order DMA prefetch DAG')
    parser.add_argument('--sd-job', action='store_true', help='refine the selected successful SD job')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--input-row', nargs=2, metavar=('ROM_BASE', 'TOKEN'),
                       type=lambda x: int(x, 0), help='successful cache-miss scenario')
    parser.add_argument('--input-handoff', choices=('irq', 'polled_idle'), default='irq',
                        help='successful input miss handoff scenario')
    group.add_argument('--input-cache-hit', action='store_true', help='caller-certified primary cache hit')
    parser.add_argument('--input-priority', action='store_true', help='model priority release on a primary cache hit')
    parser.add_argument('--resident-assets', action='store_true', help='annotate resident matrix setup witnesses')
    parser.add_argument('--router-setup', type=lambda x: int(x, 0), metavar='ROM_BASE',
                        help='successful router setup; requires --head-setup')
    parser.add_argument('--norms-setup', type=lambda x: int(x, 0), metavar='ROM_BASE',
                        help='successful Engram norms setup; requires --engram-setup')
    parser.add_argument('--engram-setup', type=lambda x: int(x, 0), metavar='ROM_BASE',
                        help='successful Engram setup; requires --resident-assets')
    parser.add_argument('--head-setup', type=lambda x: int(x, 0), metavar='ROM_BASE',
                        help='successful actual combined head setup; requires --resident-assets')
    parser.add_argument('--resident-stage', metavar='JSON', help='JSON object: asset, size, source; requires --resident-assets')
    parser.add_argument('--cart-stage', metavar='JSON', help='JSON object: name, consumers, release, size, source')
    args = parser.parse_args()
    if args.input_handoff != 'irq' and not args.input_row:
        parser.error('--input-handoff polled_idle requires --input-row')
    if args.input_priority and not args.input_cache_hit:
        parser.error('--input-priority requires --input-cache-hit')
    if args.overlap and not args.expanded:
        parser.error('--overlap requires --expanded')
    if args.norms_setup is not None and args.engram_setup is None:
        parser.error('--norms-setup requires --engram-setup')
    if args.router_setup is not None and args.head_setup is None:
        parser.error('--router-setup requires --head-setup')
    if (args.resident_stage or args.head_setup is not None or args.engram_setup is not None) and not args.resident_assets:
        parser.error('resident setup options require --resident-assets')
    # Distinct DFS files cannot occupy overlapping ROM image ranges.
    from .resident_assets import ASSET_EXTENTS, ROUTER_BYTES
    from .input_row import ROW_BYTES, VOCAB
    images = []
    if args.input_row:
        images.append(('input rows', args.input_row[0], ROW_BYTES * VOCAB))
    if args.head_setup is not None:
        images.append(('head', args.head_setup, ASSET_EXTENTS['head_a'][0] + ASSET_EXTENTS['head_b'][0]))
    if args.engram_setup is not None:
        images.append(('Engram', args.engram_setup, ASSET_EXTENTS['engram'][0]))
    if args.norms_setup is not None:
        images.append(('Engram norms', args.norms_setup, 2 * 512 * 4))
    if args.router_setup is not None:
        images.append(('router', args.router_setup, ROUTER_BYTES))
    for i, (name, start, size) in enumerate(images):
        for other, other_start, other_size in images[:i]:
            if start < other_start + other_size and other_start < start + size:
                parser.error(f'ROM images overlap: {name} and {other}')
    graph = compile_g3_reference()
    if args.expanded:
        from .full_expansion import expand_all
        graph = expand_all(graph, overlap=args.overlap)
    if args.input_row:
        from .input_row import expand_cache_miss
        graph = expand_cache_miss(graph, rom_base=args.input_row[0], token=args.input_row[1], handoff=args.input_handoff)
    if args.input_cache_hit:
        from .input_row import expand_cache_hit
        graph = expand_cache_hit(graph, input_priority=args.input_priority)
    if args.sd_job:
        from .sd_job import expand_sd_job
        graph = expand_sd_job(graph)
    if args.resident_assets:
        from .resident_assets import attach
        graph = attach(graph)
    if args.engram_setup is not None:
        from .resident_setup import stage_engram
        graph = stage_engram(graph, rom_base=args.engram_setup)
    if args.norms_setup is not None:
        from .resident_setup import stage_engram_norms
        graph = stage_engram_norms(graph, rom_base=args.norms_setup)
    if args.head_setup is not None:
        from .resident_setup import stage_head
        graph = stage_head(graph, rom_base=args.head_setup)
    if args.router_setup is not None:
        from .resident_setup import stage_router
        graph = stage_router(graph, rom_base=args.router_setup)
    if args.resident_stage:
        from .cart_staging import stage_resident
        contract = json.loads(args.resident_stage)
        if not isinstance(contract, dict):
            parser.error('--resident-stage must be an object')
        graph = stage_resident(graph, **contract)
    if args.cart_stage:
        from .cart_staging import stage
        contract = json.loads(args.cart_stage)
        if not isinstance(contract, dict) or not isinstance(contract.get('consumers'), list):
            parser.error('--cart-stage must be an object with a consumers array')
        contract['consumers'] = tuple(contract['consumers'])
        graph = stage(graph, **contract)
    print(json.dumps(summarize(graph), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
