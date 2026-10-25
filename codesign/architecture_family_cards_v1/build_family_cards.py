#!/usr/bin/env python3
"""ANALYTIC-only architecture cards; no ROM, simulator, GPU or console action."""
from pathlib import Path
from datetime import date
import hashlib, json, math, os

# PLACED COPY (t64-codesign 2026-10-25, harvest of ChatGPT thread 20261025-025227-e797 turn 1): the only change from the
# delivered script is this OUT line (env override T64_CARDS_OUT, default = this directory) and `import os`.
OUT = Path(os.environ.get("T64_CARDS_OUT", str(Path(__file__).resolve().parent)))
OUT.mkdir(parents=True, exist_ok=True)
P = lambda v,u="count",tag="ANALYTIC": {"value":v,"unit":u,"evidence":tag}
BW_FAST=19_466_000                 # PHYS, no-load, decimal B/s
BW_MIXED=18_545_000               # PHYS, loaded-soak worst, different workload
GEMV_PHYS=120_662_000             # PHYS, SOL5 production stage, MAC/s
GEMV_APPROX=130_000_000           # HYPOTHESIS, ideal optimistic shape-specific mixing only
D=512; V=8192; CTX=256; HK=2; HD=64
QO=2*D*D
KV=2*D*HK*HD
HEAD=V*D
EMBED=V*D
FFN_DENSE=3*D*1344
FFN_SHARED=3*D*704
FFN_EXPERT=3*D*640
FFN_HYBRID=3*D*1536
MAMBA_MIXER=859800
ATT_MIXER=QO+KV
STATE_S=8*64*64
SCANNED_MIXER_MAC=856064+3*STATE_S+2560+1024
KV_PER_UNIQUE=2*HK*HD*CTX       # INT8 K+V
PI_DENSE=10*(QO+KV+FFN_DENSE)//2
PI_MOE=10*(QO+KV+FFN_SHARED+FFN_EXPERT)//2
PI_HYB=(3*MAMBA_MIXER+2*ATT_MIXER+5*FFN_HYBRID)//2
PI_ENGRAM=8*512
RSP_DENSE_PREHEAD=20*(QO+FFN_DENSE)+10*KV
RSP_DENSE=RSP_DENSE_PREHEAD+HEAD
RSP_MOE_PREHEAD=20*(QO+FFN_SHARED+FFN_EXPERT)+10*KV
RSP_MOE=RSP_MOE_PREHEAD+HEAD
RSP_HYB=3*(856064+FFN_HYBRID)+2*(ATT_MIXER+FFN_HYBRID)+HEAD
ATT_MAC_DENSE=20*2*D*CTX
ATT_MAC_HYB=2*2*D*CTX
MONOMER=10*(QO+KV+FFN_DENSE)
MOE_CART_WEIGHTS=10*(QO+KV+FFN_SHARED+10*FFN_EXPERT)
H3_NONEMBED=3*MAMBA_MIXER+2*ATT_MIXER+5*FFN_HYBRID
# Conservative rounding caveat: W4 packed codes only; scales, norms, metadata omitted.
def pisweep(num):
    return [round(1000*num/BW_FAST,3),round(1000*num/BW_MIXED,3)]
def rspsweep(num):
    return [round(1000*num/GEMV_APPROX,3),round(1000*num/GEMV_PHYS,3)]
def card(id,title,shape,components,cart,pi,rsp,extra_macs,state,pi_ops,sp_ops,classification,invalidators):
    floor=max(pisweep(pi)[0],rspsweep(rsp)[0])
    return {
      "id":id,"title":title,"checkpoint":None,
      "geometry":{"evidence":"HYPOTHESIS", **shape},
      "parameters_by_component":{k:P(n,"parameters") for k,n in components.items()},
      "parameters_total":P(sum(components.values()),"parameters"),
      "cartridge_layout":cart,
      "per_token_pi":{"streamed_weight_code_bytes":P(pi,"B"),"sd_engram_staging_bytes":P(PI_ENGRAM,"B"),"raw_code_only_excludes_scales_norm_and_padding":True,
        "calculated_weight_bus_occupancy_ms_band":P(pisweep(pi),"ms/token ANALYTIC conditional bandwidth floor"),"band_anchors":"PHYS 19.466 MB/s isolated; PHYS 18.545 MB/s mixed-load extreme; neither calibrated to new ROM"},
      "rsp":{"gemv_macs":P(rsp,"MAC/token"),
        "optimistic_to_measured_stage_occupancy_ms_band":P(rspsweep(rsp),"ms/token ANALYTIC conditional stage throughput"),
        "extra_attention_scan_router_mac_equivalents":{k:P(n,"MAC-equivalent/token") for k,n in extra_macs.items()},
        "gemv_rate_transferability":"HYPOTHESIS: measured 120.662 MMAC/s whole-stage SOL5; 130 MMAC/s is an optimistic workload-mix proxy, not a measured rate for this shape"},
      "dma_counts_per_token":pi_ops | {"sp_dma_model":sp_ops},
      "state":state,
      "binding":classification,
      "analytic_ms_per_token":{"lower_bound_ms":P(round(floor,3),"ms/token, NOT end-to-end latency"),
        "upper_bound_ms":None,"finite_pi_occupancy_band_ms":P(pisweep(pi),"ms/token"),
        "finite_rsp_gemv_occupancy_band_ms":P(rspsweep(rsp),"ms/token"),
        "end_to_end_prediction_ms":None,
        "reason":"PHYS-rate arithmetic determines only resource occupancy; serial CPU, SP DMA, scan, checks, contention, placement, and schedule prevent finite end-to-end bound. Do not market these as predicted ms/token."},
      "sim_tick":"",
      "invalidated_by":invalidators,
      "quality_evidence":"UNKNOWN: no checkpoint for the specified combined family"
    }
common_invalid=[
 "new geometry fails 120.662 MMAC/s stage-rate transfer; 130 MMAC/s is not console calibrated",
 "sustained cart PI differs from PHYS 18.545..19.466 MB/s loaded/idle anchors",
 "INT4 codes need material packing/scales, extra slabs, or PI command splitting",
 "runtime weight check +36.689 ms/token is PHYS only for exact checked G5 control, not transferable",
 "CPU/RSP serialization, RI contention, I-cache layout and residual 55..76 clk/tile change scheduling",
 "Engram 15x34-B packed SD format and SD/PI FIFO arbitration not proven for this family"]
DENSE=card("dense_sd_engram","Dense streamed INT4 trunk + SD Engram",
 {"d_model":512,"blocks":10,"recurrent_passes":2,"query_heads":8,"kv_heads":2,"ffn_hidden":1344,"vocab":8192,"hot_kv_tokens":256,"engram_reads_per_token":8},
 {"attention_qo":10*QO,"attention_kv":10*KV,"swiglu_ffn":10*FFN_DENSE,"embedding":EMBED,"output_head":HEAD},
 {"PHYS_cart_SDRAM_capacity_B":P(64*1024*1024,"B","PHYS source hardware"),
  "raw_core_vocab_codes_B":P((MONOMER+EMBED+HEAD)//2,"B"),
  "layout":"10 sequential INT4 physical-layer packs loaded once then reused in second pass; resident 8K embedding/head in RDRAM; eight 512 B SD sector fetches from a separate packed Engram image",
  "sd_engram_table":"HYPOTHESIS 12x repack at ~434 decimal MB / 15 x 34 B rows per sector; distinct from 64 MiB cart SDRAM"},
 PI_DENSE,RSP_DENSE,{"attention_qk_av":ATT_MAC_DENSE},
 {"int8_shared_kv_bytes":P(10*KV_PER_UNIQUE,"B"),
  "working_set":"PHYS dense/A2 comparison D high-water 7,932,624 B from slow-PI control; this is not a new-ROM measurement",
  "scan_state_bytes":P(0,"B")},
 {"PHYS_existing_pack_pi_loads":P(10,"loads/token","SOURCE physical design"),
  "ANALYTIC_engram_pi_sector_transfers":P(8,"transfers/token"),
  "ANALYTIC_total_pi_jobs_min":P(18,"jobs/token")},
 {"evidence":"HYPOTHESIS tile-DMA model, not a production trace","rsp_gemv_tiles_prehead":P(RSP_DENSE_PREHEAD//2048,"2048-MAC tiles"),
  "potential_weight_plus_activation_dma":P(2*(RSP_DENSE_PREHEAD//2048),"ops/token"),
  "potential_output_dma_every_8_tiles":P((RSP_DENSE_PREHEAD//2048)//8,"ops/token")},
 {"class":"RSP-dominant serialized CPU/RSP compute-bound (SIM-TICK for exact G5 baseline); not purely PI-bound",
  "basis":"SIM-TICK G5 PI 713, CPU 358, RSP 472 ms; ordered CPU+RSP ~830 > PI ~713; new-ROM check changes this"},
 common_invalid + ["dense family already physically controlled but 12x packed Engram and any new geometry require new verification"])
MOE=card("lookahead_moe_sd_engram","Top-1 prev_token_early 10-expert MoE + prospective SD Engram",
 {"d_model":512,"blocks":10,"recurrent_passes":2,"query_heads":8,"kv_heads":2,"shared_ffn_hidden":704,"expert_ffn_hidden":640,"experts_per_block":10,"top_k":1,"vocab":8192,"hot_kv_tokens":256,"engram_reads_per_token":8},
 {"attention_qo":10*QO,"attention_kv":10*KV,"shared_ffn":10*FFN_SHARED,"expert_bodies":10*10*FFN_EXPERT,"router":10*D*10,"embedding":EMBED,"output_head":HEAD},
 {"PHYS_cart_SDRAM_capacity_B":P(64*1024*1024,"B","PHYS source hardware"),
  "raw_codes_excluding_router_B":P((MOE_CART_WEIGHTS+EMBED+HEAD)//2,"B"),
  "router_resident_fp32_bytes":P(10*D*10*4,"B"),
  "layout":"10 physical packs, each attention/shared FFN plus 10 physically distinct expert slabs in cart; route source exact previous-token early hidden state; one active expert per pack, read twice if loops share route; 8K head/embedding and FP32 router in RDRAM; separate SD Engram image",
  "sd_engram_table":"HYPOTHESIS, existing MoE builder cannot combine real SD Engram with MoE (capacity tool reports it unsupported)"},
 PI_MOE,RSP_MOE,{"attention_qk_av":ATT_MAC_DENSE,"router_fp32_cpu":10*D*10},
 {"int8_shared_kv_bytes":P(10*KV_PER_UNIQUE,"B"),
  "router_resident_bytes":P(10*D*10*4,"B"),
  "highwater_reference":"PHYS A2 P3p 8,152,736 B slow PI, below 8,388,608 B; prospective Engram fusion/weight check is not included",
  "scan_state_bytes":P(0,"B")},
 {"ANALYTIC_two_pack_dmas_each_of_10":P(20,"loads/token","HYPOTHESIS from A2 two-DMA packs"),
  "ANALYTIC_engram_pi_sector_transfers":P(8,"transfers/token"),
  "ANALYTIC_total_pi_jobs_min":P(28,"jobs/token"),
  "router_chunks_reference":P(400,"chunks/token","SOURCE A2 deferred 128-element chunk design")},
 {"evidence":"HYPOTHESIS tile-DMA model, extra command fences not included","rsp_gemv_tiles_prehead":P(RSP_MOE_PREHEAD//2048,"2048-MAC tiles"),
  "potential_weight_plus_activation_dma":P(2*(RSP_MOE_PREHEAD//2048),"ops/token"),
  "gemv_commands_excluding_head":P(180,"commands/token","ANALYTIC split FFNs; actual probe trace required")},
 {"class":"CPU/RSP scheduling-bound HYPOTHESIS, not PI-only; fast-PI A2 PHYS anchor exists for different SD stand-in",
  "basis":"PHYS A2 checked? NO: 913.856 ms/token fast SD-hold, P3p analog; SIM-TICK old 911.128; fast router forcing order sensitive; adding real SD and weight check unpriced"},
 common_invalid + ["real SD Engram+MoE unsupported by current builder", "per-pack check not integrated into MoE two-DMA loads",
 "prev_token_early has exact one-pass causality on tiny HOST tests but quality vs current router UNKNOWN",
 "top-2 or other expert counts are unsupported and do not inherit top-1 timing"])
HYB=card("ssm_attention_engram","H3: 3 Mamba2 mixers + 2 sparse GQA attention + SD Engram",
 {"d_model":512,"physical_layers":5,"recurrent_passes":1,"ssm_layers":3,"attention_layers":2,"attention_positions":[2,4],"ssm_inner":512,"ssm_heads":8,"ssm_head_dim":64,"ssm_state_N":64,"ffn_hidden":1536,"vocab":8192,"hot_kv_tokens":256,"engram_reads_per_token":8},
 {"mamba_mixer":3*MAMBA_MIXER,"gqa_attention_mixer":2*ATT_MIXER,"ffn":5*FFN_HYBRID,"embedding":EMBED,"output_head":HEAD},
 {"PHYS_cart_SDRAM_capacity_B":P(64*1024*1024,"B","PHYS source hardware"),
  "raw_core_vocab_codes_B":P((H3_NONEMBED+EMBED+HEAD)//2,"B"),
  "layout":"5 streamed 4-bit blocks in S-A-S-A-S order; weights contiguous in cart, 8K embedding/head in RDRAM; state stays in N64 RDRAM across tokens, sparse attention 256-token hot KV in RDRAM; Engram rows served by SD",
  "state_precision_variants":["INT16 Q15 rounded saturated reference","20-bit representable using 32-bit words, kernel UNKNOWN"]},
 PI_HYB,RSP_HYB,{"attention_qk_av":ATT_MAC_HYB,"mamba_scan_products_int16":3*3*STATE_S,"mamba_conv_products":3*2560,"mamba_skip_gate_products":3*1024},
 {"int8_attention_kv_bytes":P(2*KV_PER_UNIQUE,"B"),
  "int16_scan_state_bytes":P(3*STATE_S*2,"B"),
  "int32_scan_state_bytes":P(3*STATE_S*4,"B"),
  "int16_read_plus_write_bytes_per_token":P(2*3*STATE_S*2,"B/token"),
  "int32_read_plus_write_bytes_per_token":P(2*3*STATE_S*4,"B/token"),
  "conv_causal_cache_bytes":P(3*3840,"B"),
  "note":"HOST trained Mamba2 INT16 scan 0.19% median rel-RMS and 5.2% head-windows >1%; 20-bit 0.024% median; any N64 scan time UNKNOWN"},
 {"ANALYTIC_layer_pi_loads":P(5,"loads/token","HYPOTHESIS one per layer, ignores matrix split"),
  "ANALYTIC_engram_pi_sector_transfers":P(8,"transfers/token"),
  "ANALYTIC_total_pi_jobs_min":P(13,"jobs/token")},
 {"evidence":"HYPOTHESIS; no physical scan stopwatch",
  "scan_tiles_for_3_layers_at_8_rows_per_tile":P(3*512//8,"scan tiles/token"),
  "scan_state_dma_ops":"UNKNOWN: exact 1 KiB tile and 32-bit-limb implementation need probes",
  "gemv_tile_equivalent":P(RSP_HYB//2048,"2048-MAC tile-equivalents; nonintegral tails not modeled")},
 {"class":"UNKNOWN: PI floor dominant only conditional on scan cost and overlap; INT16 and 32-bit could become RSP/CPU-bound",
  "basis":"no PHYS scan rate; the 120.662 MMAC/s applies to GEMV only, cannot price scan or CPU nonlinearities"},
 common_invalid + ["old overlay Q15 C/int32 dot differs from main Q14 C/int64-exact scan oracle",
 "INT16 learned weights require per-layer/decay-class precision gate; INT8 state rejected; 20-bit doubles bytes and vector work UNKNOWN",
 "hybrid H3 checkpoint unavailable; 5-layer H3 not size/compute matched to dense G5 or 10-expert MoE",
 "scan tile layout, numerical parity and DMA count not built or validated"])
assert RSP_DENSE_PREHEAD==53084160 and RSP_DENSE_PREHEAD//2048==25920
assert PI_DENSE==PI_MOE==13598720 and RSP_DENSE==RSP_MOE
assert STATE_S==32768 and H3_NONEMBED==15686600
assert HYB["state"]["int16_scan_state_bytes"]["value"]==196608
assert HYB["state"]["int32_scan_state_bytes"]["value"]==393216
assert sum(x["parameters_total"]["value"] for x in [])==0
data={
 "schema":"tensor64.architecture_family_cards.frozen.v1",
 "created":"2026-10-25","owner":"t64-codesign","scope":"C-design analytical cards only; no new console, no GPU, no simulation, no checkpoints",
 "freeze_policy":"JSON exact bytes and SHA-256 immutable on handoff; any revised assumption gets a new v2 file, never mutate frozen v1",
 "measured_constants":{
 "fast_pi_bulk_B_per_s":P(BW_FAST,"B/s","PHYS 2026-10-24_fast_pi_headroom_v1.md Table/Addendum"),
 "loaded_pi_worst_B_per_s":P(BW_MIXED,"B/s","PHYS 2026-10-24_fast_pi_soak_v1.md Part 4/5; different traffic shape"),
 "rsp_gemv_stage_MAC_per_s":P(GEMV_PHYS,"MAC/s","PHYS 2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md Summary"),
 "approx_130_MMAC_per_s":P(GEMV_APPROX,"MAC/s","HYPOTHESIS approximate mix only, not measured for new shapes"),
 "rsp_tile_DMA_blocking_activation_clk":P(68.5,"RSP clocks/tile","PHYS 2026-10-24_rsp_dma_hide_arms_physical_v1.md Per-cause cost"),
 "rsp_tile_DMA_async_saving_clk":P(22.5,"RSP clocks/tile","PHYS 2026-10-24_rsp_dma_hide_arms_physical_v1.md Answer"),
 "rsp_stage_unexplained_residual_clk_range":P([55,76],"RSP clocks/tile","ANALYTIC of PHYS, 2026-10-24_rsp_dma_hide_arms_physical_v1.md Gap accounting"),
 "wcheck_delta_on_exact_g5_hold_ms":P(36.689,"ms/token","PHYS 2026-10-24_fast_pi_per_pack_check_integration_console_v1.md Verdict"),
 "mamba_scan_phys_ms":None},
 "rules":{
 "tags":"PHYS/EMU/SIM-TICK/ANALYTIC/EXTERNAL/SYNTHETIC/TOY/HYPOTHESIS; UNKNOWN represented as null or string UNKNOWN",
 "performance":"No synthetic end-to-end latency guesses. ms/token bands are resource occupancy arithmetic only; no finite E2E upper bound. sim_tick intentionally empty.",
 "float_versus_codes":"Weights 4 bits => 0.5 B/param for packed neural cores; 8K embedding and head 2,097,152 B each if INT4. Scale/prefix/alignment overhead unpriced.",
 "physical_scope":"PI and GEMV rates measured on particular N64/SC64, not new schedules; cart 64 MiB physical, N64 RDRAM 8 MiB, SD separate.",
 "integrity":"Baseline card resource bands explicitly EXCLUDE +36.689ms checked-ROM treatment; required for streamed PI, must be separately measured on new families."},
 "cards":[DENSE,MOE,HYB],
 "decision":{
 "new_probe_rom_and_sim_priority":["lookahead_moe_sd_engram","ssm_attention_engram"],
 "reuse_existing_checked_control":"dense_sd_engram",
 "why":"Existing dense G5 checked ROM has a PHYS baseline; MoE tests prefetch/real-Engram integration and routing scheduling; a minimal hybrid scan ROM measures the largest missing primitive and permits a real Tick scan stage. This is probe-priority, not a model-quality selection.",
 "hybrid_gate":"Scan strict parity Q14 C/int64 exact first; INT16 and 32-bit limb costs measured before pricing full hybrid; do not run training/KD."
 },
 "evidence_paths":[
 "AGENTS.md § Current project priority and physical-evidence rules",
 "docs/CURRENT_PROGRAM_STATUS.md § Prospective N64-native architectures",
 "docs/USER_REQUIREMENTS.md § 1-3",
 "docs/research_notes/2026-10-24_fast_pi_headroom_v1.md § Table",
 "docs/research_notes/2026-10-24_fast_pi_soak_v1.md § Parts 4-5",
 "docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md § Summary",
 "docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md §§ 1-4",
 "docs/research_notes/2026-10-14_moe_lookahead_routing_v1.md § prev_token_early",
 "docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md §§ 1-4",
 "docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md § Results",
 "docs/research_notes/2026-10-24_a2_fastpi_heldout_n3_result_v1.md § Verdict",
 "docs/research_notes/2026-10-22_event_token_sim_v1_increment6_capacity_partial.md § MoE capacity-only rows",
 "docs/research_notes/2026-10-24_rsp_dma_stopwatch_physical_v1.md § Gap accounting/Amendment 1",
 "docs/research_notes/2026-10-24_rsp_dma_hide_arms_physical_v1.md § Gap accounting",
 "docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md § Verdict",
 "docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md § Trained checkpoint falsifier",
 "docs/research_notes/2026-10-25_chatgpt_queue_c_disposition_v1.md § Task 06 T6-1..T6-14",
 "docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md § Arms/N64 reading",
 "experiments/geometry_compute_bound_v1/geometry_matched_compute.py § block_params/active_macs"]
 }
payload=json.dumps(data,sort_keys=True,indent=2,ensure_ascii=False)+"\n"
f=OUT/"2026-10-25_architecture_family_cards_frozen_v1.json"
if f.exists() and f.read_bytes()!=payload.encode():
 raise SystemExit("REFUSE: frozen JSON already exists with different contents")
if not f.exists(): f.write_text(payload)
digest=hashlib.sha256(f.read_bytes()).hexdigest()
(OUT/"2026-10-25_architecture_family_cards_frozen_v1.sha256").write_text(digest+"  "+f.name+"\n")
print("FREEZE",f,"SHA256",digest)
for c in data["cards"]:
 print(c["id"],"params",c["parameters_total"]["value"],"PI codes",c["per_token_pi"]["streamed_weight_code_bytes"]["value"],"GEMV_MAC",c["rsp"]["gemv_macs"]["value"],"PI-floor",c["analytic_ms_per_token"]["finite_pi_occupancy_band_ms"]["value"],"RSP-floor",c["analytic_ms_per_token"]["finite_rsp_gemv_occupancy_band_ms"]["value"])
