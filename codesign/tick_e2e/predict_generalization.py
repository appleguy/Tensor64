"""Frozen opt-in PI timing generalization: predict FIRST, score receipts separately.

This reads only G3's event graph and independent single-service calibrations.
It NEVER reads G3 physical token elapsed, heldout_registry or result receipts.
The slow-PI point is a counterfactual for the *synthetic reference schedule*,
not a trained-ROM prediction: trained route/content are not represented.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .inventory import Quantity
from .replay import replay
from codesign import pwd0
from .service_catalog import price_graph, pi_v2_ticks
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence
from .token_triage import TICKS_PER_MS
from .study_unpriced_pricing import price_new_services
from codesign.event_sim import g3_sim

R=Path(g3_sim.__file__).resolve().parents[2]
OUT=Path(os.environ.get('TICK_STUDY_OUTPUT',str(Path.cwd())))
# BOTH are independently captured raw-DMA observations, NOT G3 wall timing:
PI_FITS={
    'dom1_fast_5_4_15_0': ('57.967','2.407765'),
    'dom1_ctrl_5_5_15_1': ('54.429','3.162714'),
}
PI_CALIBRATION='docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md'

def pi_dma_ticks(size,domain):
    if type(size) is not int or not (512<=size<=1048576) or size%16:
        raise ValueError('PI raw fit only calibrated for 512..1048576 16B-aligned bytes')
    intercept,slope=PI_FITS[domain]
    n=Fraction(Decimal(intercept))+Fraction(Decimal(slope))*size
    return -(-n.numerator//n.denominator)

def check_independent_pi_document():
    text=(R/PI_CALIBRATION).read_text()
    for domain,(a,b) in PI_FITS.items():
        kind='fast' if '_fast_' in domain else 'control'
        needle=f'{kind} `a={a} ticks'
        if needle not in text or f'`b={b} ticks/B' not in text:
            raise ValueError('physical raw DMA calibration changed: '+domain)
    for n in (512,1024,4096,65536,131072,1048576):
        if pwd0.replaying('pwd4') and pi_dma_ticks(n,'dom1_fast_5_4_15_0')!=pi_v2_ticks(n):
            raise AssertionError('frozen Tick fast PI law differs from independent calibration')

def make_prices(graph,per_event,domain):
    zero=Quantity(0,'cp0_tick','DIAGNOSTIC_UNPRICED_ZERO','predict_generalization')
    out={}
    count=0
    for e in graph.events:
        if e.service_ref is None:continue
        key=e.id.split('.',1)[1]
        original=per_event.get(key,zero)
        if domain=='dom1_ctrl_5_5_15_1' and e.operation=='pi_weight' and e.resources==('pi',):
            original=Quantity(pi_dma_ticks(e.size.value,domain),'cp0_tick',
                              'ANALYTIC_FROM_INDEPENDENT_DMA_CALIBRATION',PI_CALIBRATION,
                              'control DOM1 raw issue/poll, not runtime PI bus/ISR')
            count+=1
        out[e.id]=original
    if domain=='dom1_ctrl_5_5_15_1' and count!=40:
        raise ValueError('exactly 20 G3 logical weight transfers per token expected')
    return out,count

def run_scenario(graph,catalog,domain,profile):
    prices,count=make_prices(graph,catalog,domain)
    spans=replay(replace(graph,complete=True,omissions=()),{},event_prices=prices)
    ends={s.event_id:s.end for s in spans if s.event_id in
          ('t0.token.bookkeeping_and_sync','t1.token.bookkeeping_and_sync')}
    t0=ends['t0.token.bookkeeping_and_sync']
    t1=ends['t1.token.bookkeeping_and_sync']
    service_ms={}
    for res in ('pi','rsp','sp_dma','cpu'):
        service_ms[res]=round(sum(s.end-s.start for s in spans
           if s.event_id.startswith('t1.') and res in s.resources and s.end>s.start)/TICKS_PER_MS,6)
    return dict(id=f'{domain}__{profile}',pi_domain=domain,extra_pricing=profile,
                cadence_ms=round((t1-t0)/TICKS_PER_MS,6),
                first_token_end_ms=round(t0/TICKS_PER_MS,6),
                second_token_end_ms=round(t1/TICKS_PER_MS,6),
                two_token_total_ms=round(max(s.end for s in spans)/TICKS_PER_MS,6),
                raw_pi_dma_source=PI_CALIBRATION,
                raw_pi_ctrl_overrides=count,
                modeled_resource_service_ms=service_ms,
                model_kind='2-token priced-only synthetic-reference schedule',
                certified_physical_bound=False)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    check_independent_pi_document()
    print('G3 graph: building 2 tokens',flush=True)
    g=compile_sequence(Spec.from_dict(supported()),2,
                       first_token=False,expanded_g3=True,cross_token_prefetch=True)
    single=SimpleNamespace(events=tuple(replace(e,id=e.id.split('.',1)[1])
                                         for e in g.events if e.id.startswith('t0.')),
                           complete=False,omissions=())
    pricing=price_graph(single,cache_profile='hot-traced',tile_profile='synthetic-cold',
                        unpack_profile='synthetic-cold',wb_profile='dirty-traced',
                        scaled_group_profile='synthetic-resident',numerics_profile='synthetic-warm',
                        dma_profile='pi_idle_lower')
    lower,lower_evidence,_=price_new_services(single,pricing.prices,'lower')
    upper,upper_evidence,_=price_new_services(single,pricing.prices,'upper')
    candidates=[
        ('dom1_fast_5_4_15_0','original_catalog',pricing.prices),
        ('dom1_fast_5_4_15_0','extra_busy_lower',lower),
        ('dom1_fast_5_4_15_0','extra_observed_upper',upper),
        ('dom1_ctrl_5_5_15_1','original_catalog',pricing.prices),
        ('dom1_ctrl_5_5_15_1','extra_observed_upper',upper),
    ]
    computed=[]
    for domain,profile,prices in candidates:
        print('REPLAY',domain,profile,flush=True)
        row=run_scenario(g,prices,domain,profile)
        print(json.dumps(row,sort_keys=True),flush=True)
        computed.append(row)
    summary=dict(schema='tick_heldout_blind_prediction_v1',
                 method='prediction-first, no physical target runtime totals read',
                 graph='2 token cross_token_prefetch expanded G3 source',
                 sources=dict(repo='codesign/tick_e2e',pi_raw=PI_CALIBRATION,
                       independent_sp_dma='codesign/tick_e2e/g3_sp_dma_geometry_calibration.json',
                       isolated_vector='codesign/tick_e2e/attention_service_calibration.json'),
                 pi_fits=PI_FITS,
                 coverage={'catalog_priced_per_token':len(pricing.prices),
                     'new_calibrated_per_token':len(upper_evidence),
                     'remaining_unpriced_per_token':len(pricing.unpriced)-len(upper_evidence),
                     'graph_event_count':len(g.events),
                     'real_trained_weight_content_encoded':False,
                     'cpu_instruction_cache_link_address_encoded':False,
                     'num_ring_slots_fixed':3,
                     'instrumentation_cost_encoded':False,
                     'cart_tokenizer_encoded':False,
                     'alternate_dense_G5x2xR2_encoded':False},
                 scenarios=computed)
    (OUT/'BLIND_PREDICTIONS.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('COMPLETE',str(OUT/'BLIND_PREDICTIONS.json'),flush=True)

if __name__=='__main__':
    main()
