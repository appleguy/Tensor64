#!/usr/bin/env python3
"""Conditional Tick resource-DAG repricing of exact RSP *integer subkernels*.

Every inserted RSP command has explicit CPU submit/sync and two SP-DMA
resource spans; costs are separate evidence classes. The graph's 61k unpriced
residue stays diagnostic-zeroed, so no scenario is a physical prediction.
"""
from dataclasses import replace
import json
from pathlib import Path
import re
from codesign.tick_e2e.event_ir import Event,Graph
from codesign.tick_e2e.full_expansion import expand_all
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.tick import CONSERVATIVE_PROFILES
from codesign.tick_e2e.token_triage import TICKS_PER_MS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MERGED=Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json')
STAGES=Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-stage-acc2-run1/stage_acc.json')
LEGACY=ROOT/'codesign/tick_e2e/LEVER8_VARIANT_REPRICING.json'
RSP_FREQ_CYCLES_PER_MS=62500.0
PHYSICAL_SP_REFERENCE_MBPS=65.4  # illustration only; no same-size physical SP calibration
PHYSICAL_BASELINE_MS=json.loads((ROOT/'codesign/binding_chain_750/lever3/OFFLOAD_PRICE.json').read_text())['physical_ref_ms']


def q(ms,tag):
    return Quantity(round(ms*TICKS_PER_MS),'cp0_tick','CONDITIONAL-'+tag,
                    'lever10/tick_reprice.py: source-specific cost estimates; not a PHYS ABBA')


def wall(spans):return max(e.end for e in spans)/TICKS_PER_MS


def analysis():
    measured={k:json.loads((HERE/('ARES_'+k.upper()+'.json')).read_text()) for k in ('expert','quant','both')}
    for k in ('expert','quant','both'):
        assert measured[k]['t75_full_crc_exact']==128 and measured[k]['returncode']==0
    input_prices=json.loads(MERGED.read_text())
    stages={s['stage']:s['cpu_only_ms'] for s in json.loads(STAGES.read_text())['stages']}
    cpu=input_prices['cpu_class_candidates']
    candidate=lambda key:cpu[key]['service_aggregate']['ms_per_call']
    in_measured={'expert':measured['expert']['ares'],'quant':measured['quant']['ares']}
    costs={
      'expert':{'calls_per_token':40,'affected_graph_events':40,'cycles':in_measured['expert']['expert_cycles']/in_measured['expert']['expert'],
                'bytes':in_measured['expert']['expert_dma_bytes']/in_measured['expert']['expert'],
                'dmas':in_measured['expert']['expert_dmas']/in_measured['expert']['expert'],
                'phase_cpu_ms':stages['expert_ffn_backend'],
                'observed_candidate_cpu_ms_per_call':candidate('expert_q6_convert_cpu')},
      'quant':{'calls_per_token':41,'affected_graph_events':40,'cycles':in_measured['quant']['quant_cycles']/in_measured['quant']['quant'],
               'bytes':in_measured['quant']['quant_dma_bytes']/in_measured['quant']['quant'],
               'dmas':in_measured['quant']['quant_dmas']/in_measured['quant']['quant'],
               'phase_cpu_ms':stages['NORM']+stages['QUANT'],
               'observed_candidate_cpu_ms_per_call':None}}
    for k,v in costs.items():
        v['ares_rsp_ms_per_call']=v['cycles']/RSP_FREQ_CYCLES_PER_MS
        v['nominal_2kb_physical_sp_rate_proxy_ms_per_call']=v['bytes']/PHYSICAL_SP_REFERENCE_MBPS/1000
    cpu_submit=candidate('rsp_submit_cpu')
    cpu_sync=candidate('rsp_syncpoint_issue_cpu')
    cpu_cache=candidate('cache_cpu')
    cpu_new=cpu_submit+cpu_sync+2*cpu_cache
    graph=replace(expand_all(compile_g3_reference(),overlap=True),complete=True,omissions=())
    catalog=price_graph(graph,**CONSERVATIVE_PROFILES)
    prices=dict(catalog.prices)
    unknown=[e for e in graph.events if e.service_ref and e.id not in prices]
    zero=Quantity(0,'cp0_tick','DIAGNOSTIC-ZERO-NOT-PHYSICAL','unpriced unfinished Tick residue')
    for e in unknown: prices[e.id]=zero
    experts=[e for e in graph.events if re.fullmatch(r'p\d+\.(eg|eu)\.unpack',e.id)]
    swiglu=[e for e in graph.events if re.fullmatch(r'p\d+\.swiglu_expert',e.id)]
    norms=[e for e in graph.events if re.fullmatch(r'p\d+\.norm_(q|ffn)',e.id) or e.id=='token.final_norm_quant']
    assert (len(experts),len(swiglu),len(norms))==(40,20,41)
    cpu_exp=costs['expert']['observed_candidate_cpu_ms_per_call']
    assert cpu_exp*40 < stages['expert_ffn_backend']
    # Incorporate merged physical q6-convert spans, but keep them as inclusive
    # (possible IRQ contamination). Stage-acc remainder assigned to CPU SwiGLU.
    for e in experts:prices[e.id]=q(cpu_exp,'INCLUSIVE-CPU-Q6-CONVERT')
    for e in swiglu:prices[e.id]=q((stages['expert_ffn_backend']-40*cpu_exp)/20,'STAGE-ACC-REMAINDER')
    for e in norms:prices[e.id]=q(costs['quant']['phase_cpu_ms']/41,'STAGE-ACC-NORM-QUANT')
    before=replay(graph,{},event_prices=prices)
    baseline_ms=wall(before)
    baseline_util={r:round(100*sum(e.end-e.start for e in before if r in e.resources)/max(e.end for e in before),3)
                   for r in ('cpu','rsp','sp_dma','pi')}
    # Cost-sensitive range: how much of the *inclusive* CPU op can be deleted?
    # Expert CPU q6 convert retains float work; quant group sums retain all
    # FP32 normalization/scale and rounding. No exclusive group-sum price exists.
    removal={'expert':[0,.05,.10,.15,cpu_exp], 'quant':[0,.01,.03,.06,.10]}
    cases={}
    for k,targets in (('expert',experts),('quant',norms)):
        c=costs[k]
        cases[k]=[]
        for recovered in removal[k]:
            extra=[];replacement=[];changed=dict(prices)
            for e in graph.events:
                if e not in targets:
                    replacement.append(e);continue
                # CPU launch -> SP input -> RSP execution -> SP output -> CPU sync
                # -> still-necessary CPU remainder, with all original deps intact.
                name=e.id
                added=[
                  ('.submit','cpu',cpu_submit+cpu_cache,e.prerequisites),
                  ('.sp_in','sp_dma',c['nominal_2kb_physical_sp_rate_proxy_ms_per_call']/2,(name+'.submit',)),
                  ('.rsp','rsp',c['ares_rsp_ms_per_call'],(name+'.sp_in',)),
                  ('.sp_out','sp_dma',c['nominal_2kb_physical_sp_rate_proxy_ms_per_call']/2,(name+'.rsp',)),
                  ('.sync','cpu',cpu_sync+cpu_cache,(name+'.sp_out',)),
                ]
                for tail,resource,ms,deps in added:
                    extra.append(Event(id=name+tail,operation='lever10_'+k+tail,
                                       prerequisites=deps,resources=(resource,),
                                       source='codesign/binding_chain_750/lever10/tick_reprice.py',
                                       service_ref='l10.'+name+tail))
                    changed[name+tail]=q(ms,'OFFLOAD-DISPATCH-DMA-OR-ARES')
                orig_ms=cpu_exp if k=='expert' else c['phase_cpu_ms']/41
                # This credit is explicitly speculative because exact CPU-only
                # sum/unpack separation has not been physically sampled.
                changed[name]=q(max(0,orig_ms-recovered),'CPU-REMAINDER')
                replacement.append(replace(e,prerequisites=(name+'.sync',)))
            scenario=Graph(tuple(replacement+extra),graph.leases,True,())
            out=replay(scenario,{},event_prices=changed)
            t=wall(out)
            saved=baseline_ms-t
            legacy=json.loads(LEGACY.read_text())['lever3_vsum']
            corrected=saved-(legacy['physical_abba']['observed_delta_ms']-legacy['frozen_prediction_ms'])
            cases[k].append({'cpu_credit_per_call_ms':round(recovered,6),
                'cpu_credit_per_token_ms':round(recovered*c['calls_per_token'],6),
                'model_wall_ms':round(t,6),'model_saving_ms':round(saved,6),
                'plus_lever3_model_error_stress_saving_ms':round(corrected,6),
                'rsp_util_diagnostic_pct':round(100*sum(s.end-s.start for s in out if 'rsp' in s.resources)/max(s.end for s in out),3),
                'sp_dma_util_diagnostic_pct':round(100*sum(s.end-s.start for s in out if 'sp_dma' in s.resources)/max(s.end for s in out),3)})
    return {'schema':'t64-lever10-ares-partial-offloads-tick-conditional-v1',
        'certified':False,'physical_abba_measured_for_this_kernel':False,
        'baseline_physical_ms_token':PHYSICAL_BASELINE_MS,'baseline_diag_tick_ms':round(baseline_ms,6),
        'baseline_diag_resource_util_percent':baseline_util,
        'unpriced_event_count':len(unknown),
        'offload_costs':costs,
        'cpu_side_candidate_costs_ms':{'submit':cpu_submit,'syncpoint':cpu_sync,'cache_per_operation':cpu_cache,
                                      'two_caches_plus_submit_sync_per_call':cpu_new},
        'sp_dma_proxy_speed_MB_s':PHYSICAL_SP_REFERENCE_MBPS,
        'lever3_frozen_model_error_ms_token':(json.loads(LEGACY.read_text())['lever3_vsum']['physical_abba']['observed_delta_ms'] - json.loads(LEGACY.read_text())['lever3_vsum']['frozen_prediction_ms']),
        'cases':cases,
        'warning':['Real linked Ares RSP instructions and SP DMA *bytes* measured; Ares DMA serviced immediately, not physical bus timing',
                   'No guest CPU queue execution in Ares. CPU per-call numbers are prior physical inclusive SOFTWARE candidate durations (may contain IRQ)',
                   'SP DMA occupation assumes 65.4 MB/s illustratively; no actual transfer-time calibration exists for 1280/32B DMA',
                   'No exclusive CPU price exists for the removed integer-only quant sums; CPU credit grid is hypothetical',
                   'Expert q6-convert candidate includes conversion to floats, which MUST stay on CPU for exact FP32',
                   'Original expanded G3 graph has >61k service events diagnostic-zeroed; replay lacks ROM overlay swap and physical scheduling',
                   'Lever3 observed minus predicted is a historical model-error stress, not a transferable physical penalty',
                   'NO ABBA gate unless an actual opt-in guest ROM and a non-speculative positive net path are proven']}


def main():
    v=analysis()
    (HERE/'TICK_REPRICE.json').write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
    print('diagnostic Tick baseline',v['baseline_diag_tick_ms'],'ms, unpriced',v['unpriced_event_count'])
    for k,s in v['cases'].items():
        print(k,'Ares',v['offload_costs'][k]['cycles'],'cycles/call, rsp ms/call',v['offload_costs'][k]['ares_rsp_ms_per_call'])
        for p in s:print('  credit',p['cpu_credit_per_call_ms'],'Tick saving',p['model_saving_ms'],'lever3-error stress',p['plus_lever3_model_error_stress_saving_ms'])
if __name__=='__main__':main()
