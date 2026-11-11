"""Count canonical G3 reference event classes without claiming completeness."""
from collections import Counter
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
    print(json.dumps(summarize(compile_g3_reference()), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
