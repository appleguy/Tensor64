"""Count canonical G3 reference event classes without claiming completeness."""
from collections import Counter
import argparse
import json

from .event_ir import Graph
from .g3_recipe import compile_g3_reference


def summarize(graph: Graph) -> dict:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    return {'complete': graph.complete, 'events': len(graph.events),
            'operations': dict(sorted(Counter(e.operation for e in graph.events).items())),
            'resources': dict(sorted(Counter(r for e in graph.events for r in e.resources).items())),
            'opaque_events': sum('opaque' in e.operation for e in graph.events),
            'omissions': list(graph.omissions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', action='store_true', help='expand all supported SP kernel classes')
    parser.add_argument('--overlap', action='store_true', help='show source-order DMA prefetch DAG')
    args = parser.parse_args()
    if args.overlap and not args.expanded:
        parser.error('--overlap requires --expanded')
    graph = compile_g3_reference()
    if args.expanded:
        from .full_expansion import expand_all
        graph = expand_all(graph, overlap=args.overlap)
    print(json.dumps(summarize(graph), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
