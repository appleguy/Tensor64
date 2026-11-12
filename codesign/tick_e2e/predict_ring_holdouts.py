"""Opt-in ring 3+2 split and 2-slot scenario, using independent DMA prices.

No calibration or decisions based on physical 894/1109 timing; score later.
The graph can express slot/lease/release topology, NOT link layout/I-cache,
RDRAM contention, actual PI ISR holds or SP-DMA hardware busy edges.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import g3_recipe
from .ring_policy_snapshot import ring_policy
from .inventory import Quantity
from .service_catalog import price_graph
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence
from .study_unpriced_pricing import price_new_services
from .predict_generalization import run_scenario

OUT=Path(os.environ.get('TICK_STUDY_OUTPUT',str(Path.cwd())))
VARIANTS=[
    ('split_shared3_expert2',3,2,False),
    ('two_full_slots_no_region_release',2,2,True),
]

def topology(variant):
    name,slots,experts,whole=variant
    if not (slots in (2,3) and 2<=experts<=slots and
            (not whole or experts==slots)):
        raise ValueError('unsupported exploratory geometry')
    g3_recipe.RING_SLOTS=slots
    graph=compile_sequence(Spec.from_dict(supported()),2,first_token=False,
                           expanded_g3=True,cross_token_prefetch=True)
    return ring_policy(graph,expert_slots=experts,whole_slot_release=whole)

def main():
    scenarios=[]
    try:
        for v in VARIANTS:
            name,slots,experts,whole=v
            print('RING_BUILD',name,flush=True)
            graph=topology(v)
            single=SimpleNamespace(
                events=tuple(replace(e,id=e.id.split('.',1)[1])
                             for e in graph.events if e.id.startswith('t0.')),
                complete=False,omissions=())
            base=price_graph(single,cache_profile='hot-traced',tile_profile='synthetic-cold',
                             unpack_profile='synthetic-cold',wb_profile='dirty-traced',
                             scaled_group_profile='synthetic-resident',numerics_profile='synthetic-warm',
                             dma_profile='pi_idle_lower')
            upper,new_records,_=price_new_services(single,base.prices,'upper')
            print('RING_PRICES',name,'baseline',len(base.prices),
                  'new',len(new_records),flush=True)
            for profile,prices in (('original_catalog',base.prices),
                                   ('extra_observed_upper',upper)):
                print('RING_REPLAY',name,profile,flush=True)
                x=run_scenario(graph,prices,'dom1_fast_5_4_15_0',profile)
                x.update(case=name,shared_slots=slots,expert_slots=experts,
                         whole_slot_release=whole,
                         physical_implementation_differences_not_modeled=True,
                         source_routing='ring_policy(cross_token_prefetch=True)')
                print(json.dumps(x,sort_keys=True),flush=True)
                scenarios.append(x)
    finally:
        g3_recipe.RING_SLOTS=3
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'RING_PREDICTIONS.json').write_text(json.dumps(dict(
        schema='g3_ring_holdout_structural_sensitivity_v1',
        method='independent source ring graph and physical calibrations ONLY',
        not_modeled=['link address/section alignment/I-cache conflicts',
                     'actual ring pass retirement and RSP command queue busy edges',
                     'physical RDRAM/PI/SP-DMA arbitration',
                     'exact effects of G3_RING_REGIONS-off runtime scheduling'],
        scenarios=scenarios),indent=2,sort_keys=True)+'\n')
    print('RING_COMPLETE',str(OUT/'RING_PREDICTIONS.json'),flush=True)

if __name__=='__main__':
    main()
