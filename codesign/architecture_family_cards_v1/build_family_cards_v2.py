#!/usr/bin/env python3
"""Reproduce v2 by correcting immutable v1. CPU arithmetic only; do not alter v1."""
from pathlib import Path
import copy, json, hashlib
P = Path(__file__).resolve().parent
V1 = P / '2026-10-25_architecture_family_cards_frozen_v1.json'
V2 = P / '2026-10-25_architecture_family_cards_frozen_v2.json'
SHA = P / '2026-10-25_architecture_family_cards_frozen_v2.sha256'
RDRAM = 8_388_608
STRETCH = 8_357_228
def tagged(n, units, label='ANALYTIC'):
    return {'value':n,'unit':units,'evidence':label}
def fp(rate, n): return round(1000*n/rate,3)
base=V1.read_bytes()
assert hashlib.sha256(base).hexdigest()=='09bf7ac4d2447df005114a8659f64d86aed61cc4104339892921b6e600fba2dd', 'immutable v1 must match original'
obj=copy.deepcopy(json.loads(base))
obj['schema']='tensor64.architecture_family_cards.frozen.v2'
obj['supersedes_sha256']=hashlib.sha256(base).hexdigest()
obj['freeze_policy']='v1 remains byte-identical; v2 freezes revised cards; revisions require v3'
obj['changes_against_v1']=[
  'M geometry was already run as physical A2 g5l2; the new work is real SD Engram plus MoE two-DMA pack integrity, not new routing behavior',
  'Exact prev_token_early has no route misprediction; cached previous-token selection across both loops is present in A2 baseline',
  'Physically demonstrated A2 cart fit requires 64DD disabled and --moe-gap protecting USB debug cart 0x3800000; new check/SD layouts need revalidation',
  'A2 remaining RDRAM is 235872 B to 8 MiB and 204492 B to owner stretch; additive source-counted ranges and unverified overhead recorded',
  'D and M use measured-sibling anchors plus named unknown deltas; H has no anchor and no fabricated latency',
  'Fast PI loaded worst 18.545 MB/s belongs to Part 4; Part 2 18.587..18.596 MB/s, Part 3 18.589 MB/s',
  'H attentions layers [2,4] in S-A-S-A-S; draft previously wrote 2 and 5 and was corrected',
  'H FFN 1536 -> 1472, bringing nonembedding parameters to +0.808% of attention-only control',
  'Three-layer scan row issue accounts are 116736 and 156672 clocks; these are NOT latency bounds'
]
anchors=obj['measured_constants']
anchors['loaded_pi_worst_B_per_s']['evidence']='PHYS docs/research_notes/2026-10-24_fast_pi_soak_v1.md Part 4 line 47 RDRAM-load arm (Part 2 18.587..18.596, Part 3 18.589)'
anchors['rsp_gemv_stage_MAC_per_s']['evidence']='PHYS docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md Summary 120.662 MMAC/s'
anchors['a2_fastpi_no_sd_hold?']=None
anchors['a2_no_sd_fast_ms']=tagged(885.294,'ms/token','PHYS docs/research_notes/2026-10-24_a2_fastpi_heldout_n3_result_v1.md Verdict p5_steady n=3')
anchors['a2_sd8_standin_hold_fast_ms']=tagged(913.856,'ms/token','PHYS docs/research_notes/2026-10-24_a2_fastpi_heldout_n3_result_v1.md Verdict p5_sd8_hold_steady n=3')
anchors['dense_checked_fastpi_hold_ms_observations']=tagged([875.922,876.073],'ms/token','PHYS docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md Verdict')

D,M,H=obj['cards']
D['benchmark_provenance']='PHYS existing fast-PI G5 dense real Engram 1x plain and checked. Prospective 12x packed SD table is untested.'
D['per_token_pi']['band_anchors']='PHYS 19.466 MB/s isolated; 18.545 MB/s RDRAM-loaded Part 4; no validated new-geometry transfer'
D['analytic_ms_per_token']['anchored_full_token_decomposition']={
 'case':'fast-PI G5 p5_sd8_hold_steady with 1x real Engram, checked, as built',
 'plain_fast_anchor_range_ms':tagged([839.298,839.319],'ms/token','PHYS 2026-10-24_fast_pi_per_pack_check_integration_console_v1.md Verdict ctrl2/ctrl1'),
 'checked_fast_anchor_range_ms':tagged([875.922,876.073],'ms/token','PHYS same source chk2/chk1'),
 'paired_check_delta_mean_ms':tagged(36.689,'ms/token','PHYS same source paired-ABBA difference'),
 'delta_real_sd_vs_standin_ms':tagged(0,'ms/token relative to anchor (already real Engram)'),
 'delta_route_second_pass_ms':tagged(0,'ms/token relative to anchor (same existing dense two-pass schedule)'),
 'delta_packed_15row_12x_engram_ms':None,
 'delta_new_alignment_and_rdram_schedule_ms':None,
 'expression':'[875.922,876.073] PHYS + UNKNOWN(15-row packed 12x Engram) + UNKNOWN(if integration changes alignment/layout). Do not independently add +36.689 to checked anchor.',
 'finite_prediction_interval_ms':None
}
D['analytic_ms_per_token']['reason']='PHYS exact G5 checked hold is an anchor interval, not an analytic prediction for future 12x SD packed variant; unknown deltas unbounded.'
M['benchmark_provenance']='PHYS existing A2 g5l2 P3p top-1 prev_token_early with synthetic weights, real FP32 router, SD stand-in; new integration is real SD Engram and per-pack verification only'
M['already_probed_family']=True
M['cartridge_layout']['layout']='PHYS A2 10 physical packs with shared record followed by 10 E=10 expert slabs, 2 PI DMAs per selected pack; reuses route across both loops; --moe-gap excludes USB debug cart address 0x3800000, and scored sessions require 64DD mode Disabled to avoid 0x3BC0000..0x3FC0000 IPL mapping. Fit was physically validated for original A2; expanded SD/check cart layout is UNVERIFIED.'
M['cartridge_layout']['fit']='PHYS A2 original cart fit established under 64DD-disabled + --moe-gap + USB logging rules. Do not infer fit for changed check directories/SD staging.'
M['cartridge_layout']['sd_engram_table']='SOURCE builder line 579 gates MoE to stand-in Engram; physical A2 SD-hold reads 8 sectors per token as stand-in. Combined real SD+MoE not built.'
M['dma_counts_per_token']['ANALYTIC_two_pack_dmas_each_of_10']['evidence']='SOURCE benchmarks/n64/heldout_x5_v6/README.md two-phase pack and 2026-10-22_a2_cdb3moe_physical_results_v1.md original A2'
M['dma_counts_per_token']['router_chunks_reference']['evidence']='SOURCE docs/research_notes/2026-10-22_event_token_sim_v1_increment4_heldout_C_results.md 400 deferred chunks/token'
M['state']['highwater_reference']='PHYS A2 P3p 8,152,736 B (slow-PI, stand-in), docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md Results; not an integrated combined ROM'
M['state']['rdram_budget_v2']={}
bud=M['state']['rdram_budget_v2']
bud['anchor_a2_standin_highwater']=tagged(8_152_736,'B','PHYS A2 P3p slow PI docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md lines 27-41')
bud['physical_8mib_limit']=tagged(RDRAM,'B','PHYS console memory capacity')
bud['owner_stretch_limit']=tagged(STRETCH,'B','SOURCE scripts/build_heldout_x5_v6.py line 62')
bud['free_to_8mib']=tagged(RDRAM-8_152_736,'B')
bud['free_to_stretch']=tagged(STRETCH-8_152_736,'B')
bud['incremental_items']=[
 {'name':'SD current 8x512-B sector buffer','bytes':tagged(0,'incremental B'), 'resident_already':tagged(4096,'B'),'evidence':'SOURCE benchmarks/n64/heldout_x5_v6/x5v6_main.c lines 175,810'},
 {'name':'SD current second 8x512-B validation buffer','bytes':tagged(0,'incremental B'), 'resident_already':tagged(4096,'B'),'evidence':'SOURCE x5v6_main.c line 176'},
 {'name':'SD existing LBA/entry/read tick arrays','bytes':tagged(0,'incremental B'), 'resident_already':tagged(96,'B'),'evidence':'SOURCE x5v6_main.c line 177: 8*3*4'},
 {'name':'cart-side SD staging 64 KiB','bytes':tagged(0,'incremental N64 RDRAM B'), 'resident_cart_staging':tagged(65536,'B'),'evidence':'SOURCE benchmarks/n64/sc64_sd_engram.h lines 22-29; cart, NOT N64 RDRAM; current A2 uses libcart direct RDRAM SD path'},
 {'name':'router FP32, routes and INT8 KV existing A2','bytes':tagged(0,'incremental B'), 'evidence':'PHYS A2 P3p includes router and state; SOURCE x5v6_main.c stream routes/margin fields'},
 {'name':'real fused Engram INT4 projected KV asset minus stand-in projection','bytes':tagged(132096,'incremental B'),'evidence':'SOURCE x5v6_main.c lines 51,1913-1929; (1024*512/2+1024*512/256)-(512*512/2+512*512/256)'},
 {'name':'real Engram norms raw and decoded copies','bytes':tagged(8192,'incremental B'),'evidence':'SOURCE x5v6_main.c lines 52,1918-1924; raw load 4096 + memalign decoded 4096; ignores heap bookkeeping'},
 {'name':'real Engram per-token evidence BSS net of stand-in','bytes':tagged(40256,'incremental B'),'evidence':'SOURCE x5v6_main.c lines 180-195,1746-1762, arithmetic net: +16384 eng_q6,+16384 xb/xa,+1088 rows,+256 lba/entry,+4096 pre,+2048 tmp,-2048 old eng_dots,+2048 extra cpu_dots =40256 (layout/alignment UNVERIFIED)'},
 {'name':'checked dense-style directory minimum 10*352','bytes':tagged(3520,'incremental B'),'evidence':'SOURCE x5v6_wcheck.h lines 6-12; dense layout only, MoE version needs more expert signatures'},
 {'name':'checked dense-style signature buffer','bytes':tagged(64,'incremental B'),'evidence':'SOURCE x5v6_wcheck.h line 12'},
 {'name':'checked code stats/event/offset arrays','bytes':tagged(527,'incremental B'),'evidence':'ANALYTIC of SOURCE 36 stats + 400 four events + 4 event count + 84 three 7x4 offset arrays + 3 bool; alignment UNVERIFIED'},
 {'name':'per-expert signature directory expansion beyond dense directory','bytes':tagged(14320,'hypothetical incremental B'),'evidence':'HYPOTHESIS: per layer 7 shared matrices + (3 FFN matrices x10 experts), 37 x 48 signature B + 8 Fletcher B =1784/layer; 10 layers = 17840 vs dense minimum 3520. Exact directory and hashing unimplemented.'},
 {'name':'extra alignment, new stack high-water, heap metadata, new ring slot, SD fuse schedule','bytes':None,'evidence':'UNVERIFIED; no combined build'},
 ]
# Analytic source counts, not an allocation guarantee
confirmed_real=132096+8192+40256
dense_check=3520+64+527
lower=confirmed_real+dense_check
extended=lower+14320
assert confirmed_real==180544 and dense_check==4111 and lower==184655 and extended==198975
bud['source_counted_minimum_delta']=tagged(lower,'B','ANALYTIC/source arithmetic conditional on current allocations')
bud['hypothetical_expert_signature_delta_total']=tagged(extended,'B','HYPOTHESIS full-bank signature layout')
bud['remaining_physical_after_minimum']=tagged(RDRAM-8_152_736-lower,'B')
bud['remaining_stretch_after_minimum']=tagged(STRETCH-8_152_736-lower,'B')
bud['remaining_physical_after_full_bank_hypothesis']=tagged(RDRAM-8_152_736-extended,'B')
bud['remaining_stretch_after_full_bank_hypothesis']=tagged(STRETCH-8_152_736-extended,'B')
bud['qualification']='Only incremental bookkeeping on the already measured stand-in A2; real Engram net alloc and checks use source arithmetic, not a linker or console high-water. Threshold can be exceeded by unknown metadata, stacks, alignment and different ring pack. Current A2 P3p measured on slow PI, not integrated fast PI.'
M['analytic_ms_per_token']['anchored_full_token_decomposition']={
 'case':'fast PI A2 P3p top-1 existing ROM (stand-in Engram), p5 no-SD vs SD-hold',
 'fast_no_sd_anchor_ms':tagged(885.294,'ms/token','PHYS 2026-10-24_a2_fastpi_heldout_n3_result_v1.md Verdict n=3'),
 'fast_sd8_standin_hold_anchor_ms':tagged(913.856,'ms/token','PHYS same source Verdict n=3'),
 'sd_hold_minus_no_sd_observed_ms':tagged(round(913.856-885.294,3),'ms/token paired-case difference','ANALYTIC of PHYS medians; not isolated SD service cost'),
 'delta_real_engram_minus_standin_compute_ms':None,
 'delta_per_pack_check_on_moe_two_dma_packs_ms':None,
 'dense_checked_minus_plain_reference_ms':tagged(36.689,'ms/token','PHYS dense only: 2026-10-24_fast_pi_per_pack_check_integration_console_v1.md Verdict; do NOT add as known MoE delta'),
 'delta_second_pass_route_reuse_ms':tagged(0,'ms/token relative to existing A2 anchor: route reuses across both loops'),
 'delta_existing_two_phase_dma_and_command_fences_ms':tagged(0,'ms/token relative to existing A2 anchor; already present; changes on integrating new check UNKNOWN'),
 'delta_extra_buffer_contend_or_icache_ms':None,
 'expression':'913.856 PHYS stand-in hold anchor + UNKNOWN(real Engram compute/gating) + UNKNOWN(MoE per-pack integrity) + UNKNOWN(integration cache/RDRAM/PI effects). 36.689 is dense sibling only, NOT a MoE additive fact.',
 'finite_prediction_interval_ms':None
}
M['analytic_ms_per_token']['reason']='A2 shape, routing and cart fit already PHYS; end-to-end known stand-in sibling anchor, unknown new real-SD and two-DMA checked integration costs.'
M['binding']={'class':'PHYS A2 fast-PI sibling CPU/RSP scheduling with real route and stand-in SD; combined real-Engram checked build bound UNKNOWN','basis':'fast A2 hold 913.856 and no-SD 885.294 PHYS n=3; prospective additions uncalibrated'}
M['invalidated_by']=[x for x in M['invalidated_by'] if not ('route' in x and 'quality' in x)]
M['invalidated_by'] += [
 '64DD IPL map overlays A2 layer-9 weights if 64DD mode is enabled (only disabled scored)',
 'USB debug offset 0x3800000 overwrites active layer-9 expert without --moe-gap',
 'per-expert checksum directory needs more signatures than dense seven-matrix record, and extra RDRAM is not verified'
]
# H: coherent S-A-S-A-S, change ONE family size parameter 1536->1472 for all FFNs
assert H['geometry']['attention_positions']==[2,4]
assert H['parameters_by_component']['ffn']['value']==5*3*512*1536
H['geometry']['ffn_hidden']=1472
H['geometry']['attention_positions']=[2,4]
H['geometry']['attention_positions_reference']='SOURCE draft H3 table amended on 2026-10-25: S-A-S-A-S uses 1-indexed layers 2 and 4; earlier text "2 and 5" was a typo'
H['parameters_by_component']['ffn']['value']=5*3*512*1472
H['parameters_total']['value']=sum(v['value'] for v in H['parameters_by_component'].values())
CTRL=5*(655360+3*512*1536)
NONEMB=H['parameters_by_component']['mamba_mixer']['value']+H['parameters_by_component']['gqa_attention_mixer']['value']+H['parameters_by_component']['ffn']['value']
assert CTRL==15_073_280 and NONEMB==15_195_080 and H['parameters_total']['value']==23_583_688
H['parameter_matching']={'control_non_embedding':tagged(CTRL,'parameters'),
 'hybrid_non_embedding':tagged(NONEMB,'parameters'),
 'change':'only FFN hidden size 1536->1472 in 5 layers; keep scan state N64',
 'delta_parameters':tagged(NONEMB-CTRL,'parameters'),
 'delta_percent':tagged(round(100*(NONEMB-CTRL)/CTRL,6),'percent'),
 'gate_percent':tagged([-3,3],'percent','SOURCE hybrid pre-registration matching rule'),
 'within_gate':True}
H['cartridge_layout']['raw_core_vocab_codes_B']['value']=(NONEMB+2*8192*512)//2
new_PI=NONEMB//2
H['per_token_pi']['streamed_weight_code_bytes']['value']=new_PI
H['per_token_pi']['calculated_weight_bus_occupancy_ms_band']['value']=[fp(19_466_000,new_PI),fp(18_545_000,new_PI)]
H['rsp']['gemv_macs']['value']=3*(856064+3*512*1472)+2*(655360+3*512*1472)+8192*512
H['rsp']['optimistic_to_measured_stage_occupancy_ms_band']['value']=[fp(130_000_000,H['rsp']['gemv_macs']['value']),fp(120_662_000,H['rsp']['gemv_macs']['value'])]
ana=H['analytic_ms_per_token']
ana['finite_pi_occupancy_band_ms']['value']=H['per_token_pi']['calculated_weight_bus_occupancy_ms_band']['value']
ana['finite_rsp_gemv_occupancy_band_ms']['value']=H['rsp']['optimistic_to_measured_stage_occupancy_ms_band']['value']
ana['lower_bound_ms']['value']=max(ana['finite_pi_occupancy_band_ms']['value'][0],ana['finite_rsp_gemv_occupancy_band_ms']['value'][0])
ana['anchored_full_token_decomposition']={
 'physical_same_family_anchor':None,
 'expression':'UNKNOWN(no PHYS same-family full-token anchor) + scan INT16/INT32 service + projections/FFNs + conv + dt activation + gated norm + sparse QK/AV + RSP/SP DMA + CPU/cache/RI + SD Engram + streamed-weight check; Tick must model scheduling, not sum busy times',
 'required_tick_stages':['5x FFN/projection GEMV','3x Mamba2 INT16 or 32-bit scan state update','3x conv1d width4','dt softplus/exp and coefficient quant','gated RMSNorm/SiLU','2x attention QKV/O, QK and AV, K/V cache','head/logit postprocess','SP DMA and state read/write cache traffic','PI streamed weights and per-pack checks','SD Engram retrieval/fusion','CPU/RSP fence, I-cache/RDRAM/RI contention'],
 'finite_prediction_interval_ms':None
}
H['analytic_ms_per_token']['reason']='No physical same-family anchor or validated scan rate: only PI/GEMV occupancy can be bounded algebraically. End-to-end upper bound remains UNKNOWN.'
H['rsp']['extra_attention_scan_router_mac_equivalents']['mamba_scan_row_scalar_issue_account_three_layers']=tagged(3*38912,'RSP issue clocks, NOT ms/token or timing')
H['rsp']['extra_attention_scan_router_mac_equivalents']['mamba_scan_row_no_pair_account_three_layers']=tagged(3*52224,'RSP issue clocks, NOT ms/token or timing')
H['state']['note']+=' This cost is independent of changed FFN width, still unpriced.'
for c in obj['cards']:
 c['sim_tick']=''
 c['analytic_ms_per_token']['upper_bound_ms']=None
 c['analytic_ms_per_token']['end_to_end_prediction_ms']=None
 c['per_token_pi']['band_anchors']='PHYS isolated 19.466 MB/s; PHYS Part 4 RDRAM-load 18.545 MB/s; PHYS Part 2 loaded 18.587..18.596; Part 3 18.589. None is a new ROM rate.'
assert H['per_token_pi']['streamed_weight_code_bytes']['value']==7_597_540
assert H['rsp']['gemv_macs']['value']==19_378_176
assert H['cartridge_layout']['raw_core_vocab_codes_B']['value']==11_791_844
assert H['parameter_matching']['within_gate']
assert [c['sim_tick'] for c in obj['cards']]==['','','']
obj['measured_constants'].pop('a2_fastpi_no_sd_hold?')
obj['evidence_paths'] += [
 'docs/research_notes/2026-10-24_fast_pi_soak_v1.md §§Part 2/Part 3/Part 4 (no Part 5)',
 'benchmarks/n64/heldout_x5_v6/README.md §§two-phase loads, routing reuse, no misprediction',
 'benchmarks/n64/heldout_x5_v6/x5v6_main.c lines 171-201, 271-277, 1913-1929',
 'benchmarks/n64/heldout_x5_v6/x5v6_wcheck.h lines 6-24',
 'benchmarks/n64/heldout_x5_v6/x5v6_wcheck_recover.h lines 23-69',
 'scripts/build_heldout_x5_v6.py lines 579-584 (real SD+MoE gate, wcheck gate)',
 'docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md §Arms, H3 attention layers 2 and 4 corrected']
payload=json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False)+'\n'
if V2.exists() and V2.read_bytes()!=payload.encode(): raise RuntimeError('V2 exists with DIFFERENT content: refuse overwrite')
if not V2.exists(): V2.write_text(payload)
sha=hashlib.sha256(V2.read_bytes()).hexdigest()
side=sha+'  '+V2.name+'\n'
if SHA.exists() and SHA.read_text()!=side: raise RuntimeError('V2 SHA sidecar exists with DIFFERENT content')
if not SHA.exists(): SHA.write_text(side)
print('V2_HASH',sha,'PARAM_H',H['parameters_total']['value'],'NONEMB_H',NONEMB,'CTRL',CTRL,'PCT',H['parameter_matching']['delta_percent']['value'],'WEIGHT_PI_H',new_PI,'MAC_H',H['rsp']['gemv_macs']['value'])
print('H_PI',H['per_token_pi']['calculated_weight_bus_occupancy_ms_band']['value'],'H_RSP',H['rsp']['optimistic_to_measured_stage_occupancy_ms_band']['value'])
print('A2_BUDGET',lower,extended,'PHYSICAL_REMAIN',bud['remaining_physical_after_minimum']['value'],bud['remaining_physical_after_full_bank_hypothesis']['value'],'STRETCH_REMAIN',bud['remaining_stretch_after_minimum']['value'],bud['remaining_stretch_after_full_bank_hypothesis']['value'])
