"""Two-token priced-only sensitivity; not a complete or steady-state bound."""
from collections import Counter
from dataclasses import replace
import json
from types import SimpleNamespace

from . import g3_recipe
from .event_ir import Graph
from .inventory import Quantity
from .replay import replay
from .service_catalog import price_graph
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence
from .token_triage import TICKS_PER_MS


def main():
    graph = compile_sequence(Spec.from_dict(supported()), 2, first_token=False,
                             expanded_g3=True, cross_token_prefetch=True)
    # Recover the default serialized prerequisites on the same expanded graph.
    events = []
    for event in graph.events:
        deps = event.prerequisites
        for token in range(2):
            for k in range(10):
                if event.id == f't{token}.load{k:02d}.shared':
                    predecessor = (f't{token}.load{k-1:02d}.expert' if k else
                                   f't{token-1}.load09.expert' if token else None)
                    if predecessor:
                        deps = tuple(x for x in deps if x != predecessor)
                    if token and k < g3_recipe.RING_SLOTS:
                        deps = (f't{token}.token.input_decode', f't{token}.load{k:02d}.expert_address')
                if token and k < g3_recipe.RING_SLOTS and event.id == f't{token}.load{k:02d}.expert_allowed':
                    deps = (f't{token}.load{k:02d}.shared', f't{token}.token.input_decode',
                            f't{token}.load{k:02d}.expert_address')
        events.append(replace(event, prerequisites=deps))
    baseline = Graph(tuple(events), graph.leases, graph.complete, graph.omissions)
    single = SimpleNamespace(events=tuple(replace(e, id=e.id.split('.', 1)[1]) for e in graph.events
                                          if e.id.startswith('t0.')), complete=False, omissions=())
    pricing = price_graph(single, cache_profile='hot-traced', tile_profile='synthetic-cold',
                          unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                          scaled_group_profile='synthetic-resident', numerics_profile='synthetic-warm',
                          dma_profile='pi_idle_lower')
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
    prices = {e.id: pricing.prices.get(e.id.split('.', 1)[1], zero)
              for e in graph.events if e.service_ref is not None}
    missing = Counter(item['operation'] for item in pricing.unpriced)
    print(json.dumps({'priced_per_token': len(pricing.prices), 'unpriced_per_token': len(pricing.unpriced),
                      'unpriced_by_operation': dict(sorted(missing.items()))}), flush=True)
    for name, candidate in [('serialized', baseline), ('ring_prefetch_fifo', graph)]:
        spans = replay(replace(candidate, complete=True, omissions=()), {}, event_prices=prices)
        ends = {s.event_id: s.end for s in spans if s.event_id in
                ('t0.token.bookkeeping_and_sync', 't1.token.bookkeeping_and_sync')}
        print(json.dumps({'scenario': name, 'two_token_ms': max(s.end for s in spans) / TICKS_PER_MS,
                          'cadence_ms': (ends['t1.token.bookkeeping_and_sync'] -
                                         ends['t0.token.bookkeeping_and_sync']) / TICKS_PER_MS}), flush=True)


if __name__ == '__main__':
    main()
