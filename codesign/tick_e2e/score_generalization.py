"""Post-prediction held-out scorecard. Never imports the predictor or reprices.

Reads already-frozen BLIND_PREDICTIONS.json and RING_PREDICTIONS.json,
THEN physical receipts. Unsupported configs keep prediction=null, optional
naive same-policy differences are explicitly NOT held-out validation.
"""
from __future__ import annotations
from decimal import Decimal
import json
import os
from pathlib import Path

if __package__:
    from .physical_inputs import holdout
else:  # Direct invocation from an archived build recipe.
    from physical_inputs import holdout
import re

D=Path(os.environ.get('TICK_STUDY_OUTPUT', Path(__file__).resolve().parent))
R=Path(os.environ.get('TICK_READONLY_REPO','/Volumes/NVM/AI_Coding_Projects/Tensor64'))
P=Path('/Volumes/NVM/Tensor64-Private/working')
P64=P/'g3_synth_champion_v1/runtime_binding'

def read(path):
    source = Path(path)
    return json.loads(holdout(source) if source.is_relative_to(P) else source.read_text())

def measured_tokens(path):
    j=read(path)
    assert j.get('passed') is True and len(j['tokens'])==128 and not j.get('mismatches')
    clocks={int(t['ticks_per_sec']) for t in j['tokens']}
    assert clocks == {46875000}
    mean=sum(Decimal(t['total_ticks']) for t in j['tokens'])/Decimal(128)/Decimal(46875)
    return float(mean)

def registered(rowname,ms,source,config,scope,**kw):
    return dict(id=rowname,observed_ms=round(float(ms),6),source=str(source),
                configuration=config,scope=scope,**kw)

def main():
    assert (D/'BLIND_PREDICTIONS.json').is_file(),'prediction must precede scoring'
    assert (D/'RING_PREDICTIONS.json').is_file(),'ring prediction must precede scoring'
    pred=read(D/'BLIND_PREDICTIONS.json')
    ring=read(D/'RING_PREDICTIONS.json')
    by_id={x['id']:x for x in pred['scenarios']}
    rb={(x['case'],x['extra_pricing']):x for x in ring['scenarios']}
    fast0=by_id['dom1_fast_5_4_15_0__original_catalog']['cadence_ms']
    fastlower=by_id['dom1_fast_5_4_15_0__extra_busy_lower']['cadence_ms']
    fastupper=by_id['dom1_fast_5_4_15_0__extra_observed_upper']['cadence_ms']
    slow0=by_id['dom1_ctrl_5_5_15_1__original_catalog']['cadence_ms']
    slowupper=by_id['dom1_ctrl_5_5_15_1__extra_observed_upper']['cadence_ms']
    physical=[]
    default_path=P64/'t75_pass28c_default_run_v1/result.json'
    physical.append(registered('pass28c_fast_default',measured_tokens(default_path),
                    default_path,'synthetic untrained G3, PI fast, interleaved ring3, 1024 alignment',
                    'same-architecture eligible: single fast configuration'))
    bound=R/'codesign/tick_e2e/g3_tick_bound_real_capture.json'
    b=read(bound)
    for k in ('plain','instrumented'):
        physical.append(registered('tick_bound_'+k,b[k]['ms_per_token'],bound,
             'synthetic G3 '+k+' physical capture, same weight geometry; instrumentation changes layout',
             'same-architecture eligible: plain only' if k=='plain' else 'instrumented overhead not modeled',
             observed_window_only=k=='instrumented'))
    schedule=R/'codesign/tick_e2e/g3_real_schedule_capture.json'
    sc=read(schedule)
    assert len(sc['runs'])==4
    for item in sc['runs']:
        rn=item['run']
        plain=rn.startswith('B')
        physical.append(registered('real_schedule_'+rn,item['ms_per_token'],schedule,
            'synthetic G3, '+('plain' if plain else 'trace-enabled')+
            ' ABBA physical run, 128 exact tokens',
            'same-architecture eligible: plain only' if plain else 'instrumented overhead not modeled',
            exact_tokens=item['tokens_exact']))
    full_events=R/'codesign/tick_e2e/g3_real_schedule_event_capture.json'
    full=read(full_events)
    assert full['status'].startswith('partial: ABBA complete')
    full_time=full['instrumented_vs_plain_ms_per_token']
    physical.append(registered('full_event_ABBA_plain',full_time['plain_mean'],full_events,
         'synthetic G3, full-event ABBA plain build',
         'same-architecture eligible: uninstrumented fast'))
    physical.append(registered('full_event_ABBA_instrumented',full_time['instrumented_mean'],full_events,
         'synthetic G3, full-event tracing/linked-layout perturbation',
         'instrumented overhead not modeled'))
    trained=R/'docs/research_notes/2026-11-11_path_to_2toks/ledger_receipts.json'
    for item in read(trained)['runs']:
        name=Path(item['path']).name
        assert item['receipt_passed'] is True and item['tokens']==128 and item['physical'] is True
        physical.append(registered(name,item['bucket_means']['total_ms'],Path(item['path'])/'result.json',
            'trained checkpoint G3, fast DOM1, same principal dimensions, different weights/token trace',
            'structural proxy ONLY: trained content/route not in G3 Tick graph',
            chain_bytes_per_token=item['chain_bytes_per_token']))
    slow_path=P/'t64_gate_guest_dev_physical_run2/result.json'
    physical.append(registered('trained_slow_dom1',measured_tokens(slow_path),slow_path,
                  'trained G3, slow DOM1 (5,5,15,1), differs from synthetic reference content/route',
                  'out-of-domain slow-PI timing sensitivity ONLY'))
    profile=R/'benchmarks/n64/g3_champ16k_runtime_v1/SPEED_PROFILE.md'
    profile_text=profile.read_text()
    for n in ('813.798122','813.792083','777.097163','777.102643'):
        assert n in profile_text
    for i,n in enumerate((813.798122,813.792083),1):
        physical.append(registered(f'alignment4096_{i}',n,profile,
            'synthetic G3, 4096-byte attention alignment and changed linked addresses',
            'I-cache/link-layout missing from graph'))
    for i,n in enumerate((777.097163,777.102643),1):
        physical.append(registered(f'alignment1024_{i}',n,profile,
            'synthetic G3, default 1024-byte attention alignment',
            'same-architecture eligible: uninstrumented fast'))
    ring_note=R/'docs/research_notes/2026-11-10_rdram_ledger_v1.md'
    text=ring_note.read_text()
    for n in ('894.050','1109.288'):
        assert n in text
    physical.append(registered('split_ring_3shared_2expert',894.050,ring_note,
        'split ring 3 shared + 2 expert, 3,640,704 B; changed linked/I-cache layout',
        'opt-in shared/expert ring topology supported; layout and bus effects unmodeled'))
    two_path=P64/'t64_ring_two_slot_run_v1/result.json'
    physical.append(registered('ring_two_full_slots',measured_tokens(two_path),two_path,
        'two-slot ring, G3_RING_REGIONS disabled, 6,203,240 B sampled',
        'opt-in 2 whole-slot model; linked layout and bus effects unmodeled'))
    for name in ('t64_tok_sc64_128_a1','t64_tok_sc64_128_a2',
                 't64_tok_sc64_128_b1','t64_tok_sc64_128_b2'):
        src=P/name/'result.json'
        rr=read(src)
        assert rr['passed'] and rr['tokens']==128
        ms=Decimal(rr['wall_ticks'])*1000/(Decimal(rr['ticks_per_sec'])*rr['tokens'])
        physical.append(registered('cart_tokenizer_'+name,ms,src,
            'old synthetic tok-sc64 cartridge-demo, inclusive token wall; A/B linked builds',
            'cart tokenizer/input/SD and old-build code placement absent'))
    # Dense G5x2xR2 is a valid frozen event_sim heldout, NOT an extra Tick row.
    doc=R/'codesign/event_sim/README.md'
    assert '836.201' in doc.read_text() and '835.497' in doc.read_text()
    physical.append(registered('dense_G5x2xR2_separate_model',835.497,doc,
        'dense F1344, real Engram, G5x2xR2 fast PI: separate event_sim prediction 836.201',
        'not expressible by G3 F704 top-1 Tick graph; SEPARATE validated model',
        other_model_prediction_ms=836.201))

    rows=[]
    for r in physical:
        rid=r['id']
        predictions={}
        applicability='unsupported'
        reason=r['scope']
        if rid in ('pass28c_fast_default','tick_bound_plain','real_schedule_B1',
                   'real_schedule_B2','alignment1024_1','alignment1024_2',
                   'full_event_ABBA_plain'):
            predictions={'fast_catalog':fast0,'fast_busy_lower':fastlower,'fast_observed_upper':fastupper}
            applicability='eligible_same_fast_three_slot_geometry'
        elif rid.startswith('t64_gate_guest_fast_profile_'):
            predictions={'fast_catalog_proxy':fast0,'fast_observed_upper_proxy':fastupper}
            applicability='partial_synthetic_proxy_trained_content_unmodeled'
        elif rid=='trained_slow_dom1':
            predictions={'control_pi_catalog_sensitivity':slow0,
                         'control_pi_upper_sensitivity':slowupper}
            applicability='partial_synthetic_proxy_trained_content_unmodeled'
        elif rid=='split_ring_3shared_2expert':
            predictions={'ring_catalog_structural':rb[('split_shared3_expert2','original_catalog')]['cadence_ms'],
                         'ring_upper_structural':rb[('split_shared3_expert2','extra_observed_upper')]['cadence_ms']}
            applicability='opt_in_ring_structural_only_not_layout'
        elif rid=='ring_two_full_slots':
            predictions={'ring_catalog_structural':rb[('two_full_slots_no_region_release','original_catalog')]['cadence_ms'],
                         'ring_upper_structural':rb[('two_full_slots_no_region_release','extra_observed_upper')]['cadence_ms']}
            applicability='opt_in_ring_structural_only_not_layout'
        if not predictions:
            r['predicted_ms']=None
            r['relative_error_percent']=None
            # Show the consequence of wrongly reusing the 3-slot default, NOT a
            # counterfactual prediction or a supported graph configuration.
            r['INVALID_reuse_default_upper_error_percent']=round(
                (fastupper-r['observed_ms'])*100/r['observed_ms'],6)
        else:
            r['numerical_comparisons']={k:dict(predicted_ms=v,
                relative_error_percent=round((v-r['observed_ms'])*100/r['observed_ms'],6),
                within_3pct=abs((v-r['observed_ms'])*100/r['observed_ms'])<=3)
                for k,v in predictions.items()}
        r['applicability']=applicability
        r['runtime_token_wall_used_to_fit_any_service_price']=False
        r['physical_result_known_to_study_before_scoring']=True
        r['prospectively_preregistered_unseen_holdout']=False
        r['timing_calibration_independent']=True
        rows.append(r)
    eligible=[r for r in rows if r['applicability']=='eligible_same_fast_three_slot_geometry']
    e3=[r['numerical_comparisons']['fast_catalog']['within_3pct'] for r in eligible]
    score=dict(schema='tick_heldout_generalization_score_v1',
        prediction_file='BLIND_PREDICTIONS.json',ring_prediction_file='RING_PREDICTIONS.json',
        scored_after_prediction=True,
        selection_policy='all named physical evidence; label unsupported rows as null, no target fitting',
        within_3pct_same_fast_geometry_all=all(e3),
        eligible_same_fast_geometry_count=len(eligible),
        independent_configuration_diversity_proven=False,
        prospectively_blind_configuration_validation=False,
        ring_topology_fit_proven=False,
        coverage_summary=dict(
            same_fast_synthetic=len(eligible),
            trained_content_only_proxy=sum(r['applicability'].startswith('partial_synthetic') for r in rows),
            opt_in_ring_structural=sum(r['applicability']=='opt_in_ring_structural_only_not_layout' for r in rows),
            unsupported=sum(r['applicability']=='unsupported' for r in rows)),
        rows=rows)
    (D/'HELDOUT_SCORES.json').write_text(json.dumps(score,indent=2,sort_keys=True)+'\n')
    lines=['# Held-out physical source scorecard','',
       'Every prediction was frozen to BLIND_PREDICTIONS.json or RING_PREDICTIONS.json BEFORE these physical receipts were read. No fitting to any row. The two-token cadence is not a proven 128-token steady-state mean. Invalid default-reuse comparisons are not predictions.','',
       '| Physical row | Physical ms | Eligible? | Pred (catalog) ms | % err | Pred (added upper) ms | % err | Evidence |',
       '|---|---:|---|---:|---:|---:|---:|---|']
    for r in rows:
        cmp=r.get('numerical_comparisons',{})
        a=(cmp.get('fast_catalog') or cmp.get('fast_catalog_proxy') or
           cmp.get('control_pi_catalog_sensitivity') or cmp.get('ring_catalog_structural'))
        b=(cmp.get('fast_observed_upper') or cmp.get('fast_observed_upper_proxy') or
           cmp.get('control_pi_upper_sensitivity') or cmp.get('ring_upper_structural'))
        num=lambda v:'n/a' if v is None else f'{v:.6f}'
        lines.append('| '+ ' | '.join([r['id'],num(r['observed_ms']),
          r['applicability'],num(a['predicted_ms'] if a else None),
          num(a['relative_error_percent'] if a else None),
          num(b['predicted_ms'] if b else None),
          num(b['relative_error_percent'] if b else None),
          str(r['source']).replace('|','/')])+' |')
    lines+=['', '**No numerical accuracy claim for unsupported rows.** Full source, DOM1, topology, and applicability metadata are retained in HELDOUT_SCORES.json.']
    (D/'HELDOUT_TABLE.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in score.items() if k!='rows'},sort_keys=True))
    for r in rows:
        brief=r.get('numerical_comparisons',{})
        print(r['id'],r['observed_ms'],r['applicability'],
              {k:v['relative_error_percent'] for k,v in brief.items()})
if __name__=='__main__':
    main()
