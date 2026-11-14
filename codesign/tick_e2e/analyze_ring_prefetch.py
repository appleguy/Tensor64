"""Two-token priced-only sensitivity; not a complete or steady-state bound."""
from collections import Counter
from pathlib import Path
from dataclasses import replace
import json
import re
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


def ring_policy(graph: Graph, *, expert_slots: int | None = None,
                whole_slot_release: bool = False) -> Graph:
    """Apply an opt-in ring policy; canonical Graph checks every ownership edge.

    The shared geometry is the RING_SLOTS setting used to compile graph.
    Expert slots may be reduced independently. Full-slot release models the
    G3_RING_REGIONS-off gate while retaining the same two PI phase services.
    No timing or memory-capacity claim is introduced by this transform.
    """
    slots = g3_recipe.RING_SLOTS
    experts = slots if expert_slots is None else expert_slots
    if type(slots) is not int or not 2 <= slots <= 10:
        raise ValueError('ring slots must be between 2 and 10')
    if type(experts) is not int or not 2 <= experts <= slots:
        raise ValueError('expert slots must be between 2 and ring slots')
    if type(whole_slot_release) is not bool:
        raise TypeError('whole_slot_release must be boolean')
    if whole_slot_release and experts != slots:
        raise ValueError('whole-slot release requires matching ring geometries')
    if experts == slots and not whole_slot_release:
        return graph

    def expert_ref(ref):
        match = re.fullmatch(r'ring(\d+)\.expert@(\d+)', ref)
        if not match:
            return ref
        absolute = int(match[2]) * slots + int(match[1])
        return f'ring{absolute % experts}.expert@{absolute // experts}'

    events = []
    for event in graph.events:
        deps = event.prerequisites
        if whole_slot_release and re.fullmatch(r't\d+\.load\d+\.shared', event.id):
            deps = tuple(d.removesuffix('.shared_retired') + '.retired'
                         if d.endswith('.shared_retired') else d for d in deps)
        match = re.fullmatch(r't(\d+)\.load(\d+)\.expert_allowed', event.id)
        if experts != slots and match:
            absolute = int(match[1]) * 10 + int(match[2])
            deps = tuple(d for d in deps if not re.fullmatch(r't\d+\.p\d+\.retired', d))
            if absolute >= experts:
                token, load = divmod(absolute - experts, 10)
                last_pass = 4 * (load // 2) + 2 + load % 2
                deps += (f't{token}.p{last_pass:02d}.retired',)
        events.append(replace(event, prerequisites=deps,
                              reads=tuple(expert_ref(r) for r in event.reads),
                              writes=tuple(expert_ref(r) for r in event.writes)))
    leases = []
    for lease in graph.leases:
        region, generation = expert_ref(f'{lease.region}@{lease.generation}').rsplit('@', 1)
        leases.append(replace(lease, region=region, generation=int(generation)))
    return Graph(tuple(events), tuple(leases), complete=False,
                 omissions=graph.omissions + ('ring topology/release alternative not physically validated',))


def serialized_baseline(graph: Graph, *, expert_slots: int | None = None) -> Graph:
    """Restore the two-token baseline without dropping a recycled-slot fence.

    Use the same RING_SLOTS setting that compiled graph. This structural helper
    retains omissions and completeness; it does not make partial timing valid.
    """
    experts = g3_recipe.RING_SLOTS if expert_slots is None else expert_slots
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
                if token and k < experts and event.id == f't{token}.load{k:02d}.expert_allowed':
                    deps = (f't{token}.load{k:02d}.shared', f't{token}.token.input_decode',
                            f't{token}.load{k:02d}.expert_address')
        events.append(replace(event, prerequisites=deps))
    return Graph(tuple(events), graph.leases, graph.complete, graph.omissions)


def main(*, expert_slots: int | None = None, whole_slot_release: bool = False,
         dma_edge: str | None = None, cpu_evidence: Path | None = None,
         rsp_command_evidence: Path | None = None, softmax_kv: float | None = None,
         pi_fifo: bool = False, pi_pass_poll: bool = False):
    graph = compile_sequence(Spec.from_dict(supported()), 2, first_token=False,
                             expanded_g3=True, cross_token_prefetch=True)
    graph = ring_policy(graph, expert_slots=expert_slots, whole_slot_release=whole_slot_release)
    if pi_pass_poll:
        from codesign.event_sim.g3_pi_poll import pi_poll_fences
        graph = pi_poll_fences(graph)
    baseline = serialized_baseline(graph, expert_slots=expert_slots)
    single = SimpleNamespace(events=tuple(replace(e, id=e.id.split('.', 1)[1]) for e in graph.events
                                          if e.id.startswith('t0.')), complete=False, omissions=())
    pricer = price_graph
    if dma_edge is not None:
        from .ring_dma_bracket import make_pricer
        pricer = make_pricer(dma_edge, 0)  # never infer attention cost from a token wall
    pricing = pricer(single, cache_profile='hot-traced', tile_profile='synthetic-cold',
                          unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                          scaled_group_profile='synthetic-resident', numerics_profile='synthetic-warm',
                          dma_profile='pi_idle_lower', **({} if softmax_kv is None else {'softmax_kv_positions': softmax_kv}))
    diagnostic_prices = pricing.prices
    if rsp_command_evidence is not None:
        from .study_unpriced_pricing import price_new_services
        diagnostic_prices,_,_ = price_new_services(single,diagnostic_prices,"upper")
    if cpu_evidence is not None:
        from .physical_cpu_pricing import price_measured_cpu
        diagnostic_prices, measured = price_measured_cpu(single, diagnostic_prices, cpu_evidence)
        print(json.dumps({'cpu_evidence': measured['sha256'],
                          'conditional_cpu_new_events': measured['new_conditional_events'],
                          'classification': 'CPU-BRACKET-NOT-EXCLUSIVE'}), flush=True)
    if rsp_command_evidence is not None:
        from .physical_rsp_command_pricing import apply_rsp_command_envelope
        diagnostic_prices,rsp_note=apply_rsp_command_envelope(single,diagnostic_prices,rsp_command_evidence)
        print(json.dumps({"rsp_command_evidence":rsp_note["sha256"],
                          "rsp_command_envelope":rsp_note["nominal_command_envelope_delta_ms"],
                          "classification":"INCLUSIVE-NOT-EXCLUSIVE"}),flush=True)
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
    prices = {e.id: diagnostic_prices.get(e.id.split('.', 1)[1], zero)
              for e in graph.events if e.service_ref is not None}
    # Diagnostic wrappers may add prices without rewriting the catalog's
    # missing list; report only events that still receive the zero placeholder.
    missing = Counter(item['operation'] for item in pricing.unpriced
                      if item['event_id'] not in diagnostic_prices)
    print(json.dumps({'label': 'SIM-UNVALIDATED', 'ring_slots': g3_recipe.RING_SLOTS,
                      'expert_slots': g3_recipe.RING_SLOTS if expert_slots is None else expert_slots,
                      'whole_slot_release': whole_slot_release, 'dma_edge': dma_edge,
                      'priced_per_token': len(diagnostic_prices), 'unpriced_per_token': sum(missing.values()),
                      'unpriced_by_operation': dict(sorted(missing.items())),
                      'zero_placeholder_label': 'DIAGNOSTIC-ASSUMPTION'}), flush=True)
    for name, candidate in [('serialized', baseline), ('ring_prefetch_fifo', graph)]:
        spans = replay(replace(candidate, complete=True, omissions=()), {}, event_prices=prices, pi_fifo=pi_fifo)
        util = {}
        for res in ('pi', 'rsp', 'cpu', 'sp_dma'):
            util[res] = round(sum(x.end - x.start for x in spans if res in x.resources) / max(x.end for x in spans), 4)
        pi = sorted((x for x in spans if 'pi' in x.resources), key=lambda x: x.start)
        gap = sum(max(0, b.start - a.end) for a, b in zip(pi, pi[1:]))
        print(json.dumps({'scenario': name, 'busy_fraction': util, 'pi_idle_gap_ms': gap / TICKS_PER_MS,
                          'pi_wait_reasons': dict(Counter(x.wait_reason for x in pi))}), flush=True)
        ends = {s.event_id: s.end for s in spans if s.event_id in
                ('t0.token.bookkeeping_and_sync', 't1.token.bookkeeping_and_sync')}
        total = max(s.end for s in spans)
        busy = Counter()
        for span in spans:
            for resource in span.resources:
                busy[resource] += span.end - span.start
        print(json.dumps({'label': 'SIM-UNVALIDATED', 'scenario': name,
                          'two_token_ms': total / TICKS_PER_MS,
                          'resource_utilization_two_token_pct':
                              {r: 100 * ticks / total for r, ticks in sorted(busy.items())},
                          'cadence_ms': (ends['t1.token.bookkeeping_and_sync'] -
                                         ends['t0.token.bookkeeping_and_sync']) / TICKS_PER_MS}), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ring-slots', type=int, choices=range(2, 11), default=3)
    parser.add_argument('--expert-slots', type=int)
    parser.add_argument('--whole-slot-release', action='store_true')
    parser.add_argument('--dma-edge', choices=('lower', 'upper'))
    parser.add_argument('--cpu-evidence', type=Path,
                        help='lossless physical six-capture CPU source, conditional prices only')
    parser.add_argument('--rsp-command-evidence', type=Path,
                        help='physically measured inclusive Key/Value command envelope; diagnostic only')
    parser.add_argument('--softmax-kv', type=float, help='price ordered_softmax_quant at the in-situ physical mean scaled to this kv length')
    parser.add_argument('--pi-fifo', action='store_true', help='arbitrate tied PI requests oldest-ready first')
    parser.add_argument('--pi-pass-poll', action='store_true',
                        help='opt-in source-backed ring pass-poll issue and token-input PI fences')
    args = parser.parse_args()
    g3_recipe.RING_SLOTS = args.ring_slots
    main(expert_slots=args.expert_slots, whole_slot_release=args.whole_slot_release,
         dma_edge=args.dma_edge, cpu_evidence=args.cpu_evidence,
         rsp_command_evidence=args.rsp_command_evidence, softmax_kv=args.softmax_kv,
         pi_fifo=args.pi_fifo, pi_pass_poll=args.pi_pass_poll)
