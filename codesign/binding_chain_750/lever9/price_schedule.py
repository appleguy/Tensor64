#!/usr/bin/env python3
"""Lever9 ring ownership sensitivity in Tick; never a physical timing certificate.

Keep the stock kernel/services, serialize physical shared/expert issuance,
model independent shared/rear generations, and replay six tokens to cover the
common three/four-slot rotation period. Missing services receive explicit
DIAGNOSTIC-ASSUMPTION zeros only in the replay copy; no catalog is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codesign.tick_e2e import g3_recipe
from codesign.tick_e2e.analyze_ring_prefetch import ring_policy
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.physical_cpu_pricing import price_measured_cpu
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence
from codesign.tick_e2e.token_triage import TICKS_PER_MS

HERE = Path(__file__).resolve().parent
EVIDENCE = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json')
REPRICING = ROOT / 'codesign/tick_e2e/LEVER8_VARIANT_REPRICING.json'
CERTIFICATION = ROOT / 'codesign/tick_e2e/LEVER8_CERTIFICATION_SUMMARY.json'
PROFILES = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                scaled_group_profile='synthetic-resident', numerics_profile='synthetic-warm',
                dma_profile='pi_idle_lower')
SHARED_BYTES, EXPERT_BYTES = 883328, 495360
PREFIX_BYTES, TAIL_BYTES = 198144, 685184
BASELINE_PEAK, HARD_LIMIT, STRICT_LIMIT = 7579584, 8357228, 7597480
LOAD_RE = re.compile(r't(\d+)\.load(\d+)\.(prefix|tail|shared|expert|expert_allowed)$')


def memory(shared_slots: int, expert_slots: int, reclaimed_bytes: int = 0) -> dict:
    baseline = 3 * (SHARED_BYTES + EXPERT_BYTES)
    allocation = shared_slots * SHARED_BYTES + expert_slots * EXPERT_BYTES
    projected = BASELINE_PEAK + allocation - baseline - reclaimed_bytes
    return dict(shared_slots=shared_slots, expert_slots=expert_slots,
                ring_bytes=allocation, ring_delta_bytes=allocation-baseline,
                assumed_reclaimed_bytes=reclaimed_bytes,
                measured_baseline_peak_bytes=BASELINE_PEAK,
                projected_peak_bytes=projected, measured_variant_peak=False,
                hard_limit_bytes=HARD_LIMIT, hard_margin_bytes=HARD_LIMIT-projected,
                strict_limit_bytes=STRICT_LIMIT, strict_margin_bytes=STRICT_LIMIT-projected,
                feasible_without_more_reclamation=projected <= HARD_LIMIT)


def split_front_policy(graph: Graph, shared_slots: int = 4, *, tail_gate_at_tail: bool = False) -> Graph:
    """3 QKV prefixes / 4 tails / 3 experts with source last-reader fences."""
    if shared_slots != 4:
        raise ValueError('split policy expects four coarse shared slots')
    ring = re.compile(r'ring(\d+)\.shared@(\d+)')
    def logical(ref):
        match = ring.fullmatch(ref)
        return int(match[2])*shared_slots+int(match[1]) if match else None
    def region(absolute, part):
        slots = 3 if part == 'prefix' else 4
        return f'ring{absolute%slots}.{part}@{absolute//slots}'
    def last_pass(absolute, suffix):
        token, load = divmod(absolute,10)
        return f't{token}.p{4*(load//2)+2+load%2:02d}.{suffix}'
    result=[]
    for event in graph.events:
        match=re.fullmatch(r't(\d+)\.load(\d+)\.shared',event.id)
        if match:
            token,load=int(match[1]),int(match[2]); absolute=10*token+load
            stem=event.id.removesuffix('.shared')
            prefix_deps=tuple(d for d in event.prerequisites
                              if not re.fullmatch(r't\d+\.p\d+\.shared_retired',d))
            if absolute>=3:prefix_deps+=(last_pass(absolute-3,'prefix_release_poll'),)
            if absolute>=4 and not tail_gate_at_tail:prefix_deps+=(last_pass(absolute-4,'shared_retired'),)
            result.append(replace(event,id=stem+'.prefix',prerequisites=prefix_deps,
                          source='lever9 split prefix/tail byte-ratio sensitivity',
                          service_ref=stem+'.prefix',size=replace(event.size,value=PREFIX_BYTES),
                          writes=(region(absolute,'prefix'),)))
            dispatch=stem+'.extra_descriptor'
            result.append(Event(dispatch,'lever9_extra_descriptor',(stem+'.prefix',),('cpu',),
                                'lever9 unmeasured extra PI descriptor/ISR',dispatch))
            tail_deps=(dispatch,)
            if absolute>=4 and tail_gate_at_tail:tail_deps+=(last_pass(absolute-4,'shared_retired'),)
            result.append(replace(event,id=stem+'.tail',prerequisites=tail_deps,
                          source='lever9 split prefix/tail byte-ratio sensitivity',
                          service_ref=stem+'.tail',size=replace(event.size,value=TAIL_BYTES),
                          writes=(region(absolute,'tail'),)))
            result.append(replace(event,operation='fence',prerequisites=(stem+'.tail',),
                                  resources=(),service_ref=None,size=None,writes=()))
            continue
        callback_pass=re.fullmatch(r't\d+\.p(\d+)\.rope_kv',event.id)
        if callback_pass and int(callback_pass[1])%4>=2:
            callback=event.id.removesuffix('.rope_kv')+'.prefix_release_poll'
            result.append(Event(callback,'lever9_release_poll',event.prerequisites,('cpu',),
                                'lever9 unmeasured QKV callback and guarded poll',callback))
            event=replace(event,prerequisites=(callback,))
        def remap(ref):
            absolute=logical(ref)
            if absolute is None:return ref
            part='prefix' if re.match(r't\d+\.p\d+\.(q|k|v)\.',event.id) else 'tail'
            return region(absolute,part)
        result.append(replace(event,reads=tuple(remap(r) for r in event.reads),
                              writes=tuple(remap(r) for r in event.writes)))
    leases=[]
    for lease in graph.leases:
        absolute=logical(f'{lease.region}@{lease.generation}')
        if absolute is None:
            leases.append(lease);continue
        stem=lease.acquire.removesuffix('.shared')
        for part,suffix in (('prefix','prefix_release_poll'),('tail','shared_retired')):
            name,generation=region(absolute,part).rsplit('@',1)
            leases.append(Lease(name,int(generation),stem+'.'+part,last_pass(absolute,suffix)))
    return Graph(tuple(result),tuple(leases),complete=False,
                 omissions=graph.omissions+('extra PI descriptor/ISR, release callback/poll service and split transfer contention unmeasured',))


def split_memory() -> dict:
    result=memory(3,3)
    allocation=3*PREFIX_BYTES+4*TAIL_BYTES+3*EXPERT_BYTES
    delta=allocation-result['ring_bytes']
    projected=BASELINE_PEAK+delta
    result.update(prefix_slots=3,tail_slots=4,expert_slots=3,prefix_bytes=PREFIX_BYTES,tail_bytes=TAIL_BYTES,
                  ring_bytes=allocation,ring_delta_bytes=delta,projected_peak_bytes=projected,
                  hard_margin_bytes=HARD_LIMIT-projected,strict_margin_bytes=STRICT_LIMIT-projected,
                  feasible_without_more_reclamation=projected<=HARD_LIMIT)
    result.pop('shared_slots')
    return result


def pi_metrics(spans) -> dict:
    """Distinguish PI transfer services from inclusive two-phase residence.

    Firmware pi_window_ticks spans shared issue through expert completion;
    phase3 rear ownership waiting lies INSIDE it while the bus can be idle.
    """
    loads = {}
    for span in spans:
        match = LOAD_RE.fullmatch(span.event_id)
        if match:
            loads.setdefault((int(match[1]), int(match[2])), {})[match[3]] = span
    rows = []
    for (token, load), phases in sorted(loads.items()):
        s = phases.get('prefix',phases['shared'])
        tail = phases.get('tail',phases['shared'])
        e, allowed = phases['expert'], phases['expert_allowed']
        shared_service = s.end-s.start+(tail.end-tail.start if 'tail' in phases else 0)
        rows.append(dict(token=token, load=load,
                         pi_service_ms=(shared_service+e.end-e.start)/TICKS_PER_MS,
                         prefix_to_tail_dispatch_ms=max(0,tail.start-s.end)/TICKS_PER_MS if 'tail' in phases else 0,
                         shared_to_expert_residence_ms=(e.end-s.start)/TICKS_PER_MS,
                         rear_eligibility_wait_ms=max(0,allowed.end-tail.end)/TICKS_PER_MS,
                         expert_issue_after_eligible_ms=max(0,e.start-allowed.end)/TICKS_PER_MS,
                         shared_start=s.start, expert_end=e.end))
    count = 1 + max(x['token'] for x in rows)
    by_token = []
    for token in range(count):
        selected = [x for x in rows if x['token'] == token]
        by_token.append(dict(token=token, **{key:sum(x[key] for x in selected) for key in
                    ('pi_service_ms','shared_to_expert_residence_ms','prefix_to_tail_dispatch_ms','rear_eligibility_wait_ms',
                     'expert_issue_after_eligible_ms')}))
    gap_by_token=[0.0]*count
    for a,b in zip(rows,rows[1:]):
        gap_by_token[b['token']]+=max(0,b['shared_start']-a['expert_end'])/TICKS_PER_MS
    gaps=gap_by_token
    return dict(per_token=by_token,
                sum_load_residence_ms=sum(x['shared_to_expert_residence_ms'] for x in rows),
                sum_weight_pi_service_ms=sum(x['pi_service_ms'] for x in rows),
                between_load_fifo_gaps_ms=sum(gaps),
                between_load_fifo_gap_ms_by_token=gap_by_token,
                mean_last_three_fifo_gap_ms=statistics.mean(gap_by_token[-3:]),
                mean_last_three={key:statistics.mean(x[key] for x in by_token[-3:]) for key in
                    ('pi_service_ms','shared_to_expert_residence_ms','prefix_to_tail_dispatch_ms','rear_eligibility_wait_ms',
                     'expert_issue_after_eligible_ms')},
                caveat='PI catalog service is isolated-bus timing; residence includes modeled rear wait. Neither equals measured bus occupancy.')


def scenario(shared_slots: int, expert_slots: int, count: int, evidence: Path, *, split=False, tail_gate_at_tail=False) -> dict:
    prior = (g3_recipe.RING_SLOTS, g3_recipe.REAR_BYTES,
             g3_recipe.WHOLE_SLOT_RELEASE, g3_recipe.LAZY_RETIRE)
    try:
        g3_recipe.RING_SLOTS = shared_slots
        g3_recipe.REAR_BYTES = 0
        g3_recipe.WHOLE_SLOT_RELEASE = False
        g3_recipe.LAZY_RETIRE = False
        print(json.dumps({'progress':'compile','topology':'prefix3-tail4-expert3' if split else f'shared{shared_slots}-expert{expert_slots}','tokens':count}), flush=True)
        graph = compile_sequence(Spec.from_dict(supported()), count, first_token=False,
                                 expanded_g3=True, cross_token_prefetch=True)
        graph = ring_policy(graph, expert_slots=expert_slots)
        if split:graph=split_front_policy(graph, tail_gate_at_tail=tail_gate_at_tail)
    finally:
        (g3_recipe.RING_SLOTS,g3_recipe.REAR_BYTES,
         g3_recipe.WHOLE_SLOT_RELEASE,g3_recipe.LAZY_RETIRE) = prior
    single = SimpleNamespace(events=tuple(replace(e,id=e.id.split('.',1)[1]) for e in graph.events
                                          if e.id.startswith('t0.')), complete=False, omissions=())
    catalog = price_graph(single, **PROFILES)
    measured, receipt = price_measured_cpu(single, catalog.prices, evidence)
    if split:
        from codesign.tick_e2e.service_catalog import pi_v2_ticks
        total_ticks=pi_v2_ticks(SHARED_BYTES)
        prefix_ticks=round(total_ticks*PREFIX_BYTES/SHARED_BYTES)
        for event in single.events:
            if event.operation=='pi_weight' and event.id.endswith(('.prefix','.tail')):
                ticks=prefix_ticks if event.id.endswith('.prefix') else total_ticks-prefix_ticks
                measured[event.id]=Quantity(ticks,'cp0_tick','DIAGNOSTIC-ASSUMPTION',
                    'lever9 original shared PI fit split in byte ratio; additional descriptor excluded',
                    'Conditional isolated shared service preservation; no physical split-DMA timing measured')
    missing = Counter(e.operation for e in single.events if e.service_ref is not None and e.id not in measured)
    zero = Quantity(0,'cp0_tick','DIAGNOSTIC-ASSUMPTION','UNPRICED-ZERO-NOT-MEASURED')
    prices = {e.id:measured.get(e.id.split('.',1)[1],zero)
              for e in graph.events if e.service_ref is not None}
    print(json.dumps({'progress':'replay','topology':'prefix3-tail4-expert3' if split else f'shared{shared_slots}-expert{expert_slots}',
                      'events':len(graph.events),'unpriced_per_token':sum(missing.values())}), flush=True)
    spans = replay(replace(graph,complete=True,omissions=()), {}, event_prices=prices)
    ends = {int(s.event_id.split('.')[0][1:]):s.end for s in spans
            if s.event_id.endswith('.token.bookkeeping_and_sync')}
    cadences = [(ends[i]-ends[i-1])/TICKS_PER_MS for i in range(1,count)]
    wall = max(x.end for x in spans)
    busy = Counter()
    for span in spans:
        for resource in span.resources:
            busy[resource] += span.end-span.start
    result = dict(shared_slots=shared_slots,expert_slots=expert_slots,tokens=count,
                  label='SIM-UNVALIDATED-CONDITIONAL',certified=False,
                  event_count=len(graph.events),lease_count=len(graph.leases),
                  graph_ownership_validated=True,graph_omissions=list(graph.omissions),
                  unpriced_events_per_token=sum(missing.values()),
                  unpriced_by_operation=dict(sorted(missing.items())),
                  unpriced_zero_placeholder=True, catalog_profiles=PROFILES,
                  physical_cpu_input_sha256=receipt['sha256'],
                  newly_count_matched_cpu_events_per_token=receipt['new_conditional_events'],
                  cadence_ms=cadences,mean_last_three_cadence_ms=statistics.mean(cadences[-3:]),
                  first_to_last_end_ms=(ends[count-1]-ends[0])/TICKS_PER_MS,
                  modeled_resource_utilization_pct={r:100*v/wall for r,v in sorted(busy.items())},
                  pi=pi_metrics(spans),memory=split_memory() if split else memory(shared_slots,expert_slots),
                  split_front3_tail4_expert3=split,extra_unpriced_descriptors_per_token=10 if split else 0,
                  extra_unpriced_release_polls_per_token=10 if split else 0,
                  prefix_and_tail_must_both_be_free_before_issue=bool(split and not tail_gate_at_tail))
    print(json.dumps({'progress':'finished','topology':'prefix3-tail4-expert3' if split else f'shared{shared_slots}-expert{expert_slots}',
                      'cadence_ms':result['mean_last_three_cadence_ms']}),flush=True)
    return result


def heldout(repricing: dict, scenarios: dict, tolerance_ms: float = 10.0) -> dict:
    physical = repricing['lever7_split_ring']['physical_abba']['observed_delta_ms']
    modeled = (scenarios['failed_4x2']['mean_last_three_cadence_ms'] -
               scenarios['baseline_3x3']['mean_last_three_cadence_ms'])
    error = modeled-physical
    return dict(physical_lever7_delta_ms=physical,modeled_lever7_delta_ms=modeled,
                error_ms=error,absolute_error_ms=abs(error),diagnostic_tolerance_ms=tolerance_ms,
                gate_passed=abs(error)<=tolerance_ms,
                gate_is_sufficient_for_certification=False,
                reason='A fixed 10-ms held-out error gate can reject timing trust; passing cannot certify omitted device services.',
                old_frozen_prediction_ms=repricing['lever7_split_ring']['frozen_prediction_ms'],
                old_cpu_overlay_prediction_ms=repricing['lever7_split_ring']['re_predicted_delta_ms'],
                old_cpu_overlay_error_ms=repricing['lever7_split_ring']['re_prediction_error_ms'])


def report(scenarios: dict, repricing: dict, certification: dict, build_lock: dict) -> dict:
    route = certification['route_observations']
    sampled_total = route['sampled_ring_owner_release_gap_ms_two_token']
    base = scenarios['baseline_3x3']['mean_last_three_cadence_ms']
    candidate=scenarios['candidate_prefix3_tail4_expert3']
    mem=candidate['memory']; linked=build_lock['memory']['extra_linked_extent_bytes']
    if mem['ring_delta_bytes']!=build_lock['memory']['extra_ring_bytes']:
        raise ValueError('build and modeled ring allocations disagree')
    extra=mem['ring_delta_bytes']+linked; peak=BASELINE_PEAK+extra
    if peak!=build_lock['memory']['projected_highwater_bytes']:
        raise ValueError('build and modeled peak calculations disagree')
    mem.update(extra_linked_extent_bytes=linked,extra_total_bytes=extra,
               extra_total_KiB=extra/1024,projected_peak_bytes=peak,
               hard_margin_bytes=HARD_LIMIT-peak,strict_margin_bytes=STRICT_LIMIT-peak,
               strict_tier_optin_override=build_lock['memory']['strict_tier_optin_override'],
               build_lock_source=str(HERE/'BUILD_LOCK.json'))
    for item in scenarios.values():
        item['modeled_steady_weight_pi_utilization_pct']=100*item['pi']['mean_last_three']['pi_service_ms']/item['mean_last_three_cadence_ms']
    return dict(schema='lever9-ring-release-tick-sensitivity-v1',certified=False,
                physical_variant_measured=False,source_scope='baseline service candidates; no lever9 device service or wall measurement',
                physical_sources={'cpu_input':str(EVIDENCE),'repricing':str(REPRICING),'certification':str(CERTIFICATION)},
                capture_scope={'sampled_tokens':2,'sampled_ring_gap_total_ms':sampled_total,
                               'sampled_ring_gap_mean_ms_per_sampled_token':sampled_total/2,
                               'sampled_sd_hold_total_ms':route['sampled_sd_hold_gap_ms_two_token'],
                               'eligibility_to_issue_max_ms':route['max_eligibility_observation_to_issue_ms'],
                               'representative_of_128_token_average':False,
                               'gap_is_device_exclusive':False},
                physical_lever7=repricing['lever7_split_ring']['physical_abba'],
                heldout_validation=heldout(repricing,scenarios),scenarios=scenarios,
                conditional_deltas_ms={name:s['mean_last_three_cadence_ms']-base for name,s in scenarios.items()},
                conditional_efficiency={name:{
                    'added_ring_RDRAM_bytes':s['memory']['ring_delta_bytes'],
                    'added_ring_RDRAM_KiB':s['memory']['ring_delta_bytes']/1024,
                    'added_total_RDRAM_bytes':s['memory'].get('extra_total_bytes',s['memory']['ring_delta_bytes']),
                    'added_total_RDRAM_KiB':s['memory'].get('extra_total_bytes',s['memory']['ring_delta_bytes'])/1024,
                    'modeled_ms_token_saved':base-s['mean_last_three_cadence_ms'],
                    'modeled_ms_token_saved_per_added_RDRAM_KiB':
                        (base-s['mean_last_three_cadence_ms'])/(s['memory'].get('extra_total_bytes',s['memory']['ring_delta_bytes'])/1024),
                    'includes_linked_code_data_overhead':'extra_total_bytes' in s['memory'],
                    'physical_gain_measured':False}
                    for name,s in scenarios.items() if s['memory']['ring_delta_bytes']>0},
                trust={'ownership_edges':'Graph validates acquire/read/release and nonoverlap across all modeled generations.',
                       'timing':'Untrusted for a physical win or 750-ms certification until independent device timings and held-out variant agreement exist.',
                       'relative_candidate':'Three QKV prefixes retire at guarded callback after final Q; four tails retire after W_D; both front regions must be free before prefix issue. Three expert rears preserve baseline rear capacity.',
                       'uncertainty':['Unpriced CPU/PI/RSP/SP-DMA and IRQ/cache/RDRAM interactions are not zero in hardware.',
                                      'Physical PI software window includes shared-to-expert ownership wait; do not reuse it as transfer service.',
                                      'Six tokens cover the common ring rotation, not the physical 128-token context-length sweep.',
                                      'No whole-token residual or lever7 wall delta was fitted as a service price.',
                                      'Extra descriptor uses unresolved CPU arbitration: modeled prefix-to-tail dispatch can wait on atomic CPU work; it is not tail ownership wait or measured ISR latency.',
                                      'Split 3-prefix/4-tail/3-expert memory must include build text/BSS and prove physical guards; default-off host parity does not establish hardware speed.']})


def alternative_report(limit: dict, selected: dict) -> dict:
    current=selected['scenarios']['candidate_prefix3_tail4_expert3']
    if current['extra_unpriced_release_polls_per_token']!=10:
        raise ValueError('selected receipt must reflect final-pass-only callback ABI')
    baseline=selected['scenarios']['baseline_3x3']['mean_last_three_cadence_ms']
    improvement=current['mean_last_three_cadence_ms']-limit['mean_last_three_cadence_ms']
    return dict(schema='lever9-optimistic-full4shared3rear-limit-v1',certified=False,
                physical_measured=False,source_scope='conditional unchanged CPU overlay and six-token Tick scenario',
                not_a_hardware_bound=True,topology=limit,
                selected_candidate_ms=current['mean_last_three_cadence_ms'],baseline_ms=baseline,
                conditional_gain_over_selected_ms=improvement,
                conditional_gain_over_baseline_ms=baseline-limit['mean_last_three_cadence_ms'],
                alternative_followup_threshold_ms=5.0,followup_warranted=improvement>=5,
                memory_feasible_as_built=False,
                interpretation='4 whole shared/3 rear is over budget. This is a diagnostic optimistic topology probe for Q4/KV2-or-3/tail4/rear3 before its early-KV gates and extra DMA overhead. Greedy CPU/resource arbitration means it is not a mathematical bound or implementation claim.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens',type=int,default=6)
    parser.add_argument('--cpu-evidence',type=Path,default=EVIDENCE)
    parser.add_argument('--out',type=Path,default=HERE/'PRICING.json')
    parser.add_argument('--reuse-baselines',type=Path,help='Reuse verified same-input baseline/failed topology receipts; candidate always reruns')
    parser.add_argument('--alternative-limit-out',type=Path,help='Price full4shared3rear diagnostic limit, preserving existing PRICING.json')
    args = parser.parse_args()
    if args.tokens<6 or args.tokens%6:
        parser.error('--tokens must be a positive multiple of six to cover both ring rotations')
    if args.alternative_limit_out:
        selected=json.loads((HERE/'PRICING.json').read_text())
        limit=scenario(4,3,args.tokens,args.cpu_evidence)
        result=alternative_report(limit,selected)
        args.alternative_limit_out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='topology'}),flush=True)
        return
    scenarios = {}
    reusable=json.loads(args.reuse_baselines.read_text())['scenarios'] if args.reuse_baselines else {}
    input_sha=sha256(args.cpu_evidence.read_bytes()).hexdigest()
    for name,shared,expert,split in [('baseline_3x3',3,3,False),('failed_4x2',4,2,False),('candidate_prefix3_tail4_expert3',4,3,True)]:
        if not split and name in reusable:
            item=reusable[name]
            if (item['tokens'],item['shared_slots'],item['expert_slots'],item['physical_cpu_input_sha256']) != (args.tokens,shared,expert,input_sha):
                raise ValueError('baseline receipt does not match token/geometry/evidence input')
            scenarios[name]=item
        else:
            scenarios[name] = scenario(shared,expert,args.tokens,args.cpu_evidence,split=split)
    result=report(scenarios,json.loads(REPRICING.read_text()),json.loads(CERTIFICATION.read_text()),
                  json.loads((HERE/'BUILD_LOCK.json').read_text()))
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'out':str(args.out),'conditional_deltas_ms':result['conditional_deltas_ms'],
                      'heldout':result['heldout_validation'],'certified':False}),flush=True)


if __name__=='__main__':main()
