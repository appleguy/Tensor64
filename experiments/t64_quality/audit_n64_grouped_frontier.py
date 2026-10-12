#!/usr/bin/env python3
"""Conditional, physical-anchored G3/G8/G9 RDRAM and PI Pareto admission.

Actual N64 measurements are ONLY the G3 synthetic source and heap probes.
G8/G9 bounds use verified Windows model geometry and *assume* they achieve
G3's measured PI rate. Projected heap reserves are NOT physical measurements
and do not include a real decoder/attention/tokenizer/allocator high-water.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path

PHYS=Path("docs/research_notes/2026-10-12_increment5_physical_256k_prefetch_heap_v1.json")
WIN=Path("docs/research_notes/2026-10-12_increment2_wrx80_G8G9_deep_sha_pins_v1.json")
SPEED_SAFETY_FREE_RESERVE=1_230_000
RDRAM_PHYSICAL=8_388_608

def bus_ceiling_tok_s(rate_MBps:float,bytes_per_token:int)->float:
    if rate_MBps<=0 or bytes_per_token<=0:raise ValueError("invalid rate/traffic")
    return rate_MBps*1e6/bytes_per_token

def one_group_bytes(rdram:dict)->int:
    # Each group has precisely two physical blocks. The old double-buffer
    # geometry reserves 1 complete group + 1 physical layer (=1.5 group).
    sized=rdram["core_stream_double_buffer_bytes"]
    if sized%3!=0:raise ValueError("unexpected group/layer layout")
    return 2*sized//3

def build():
    p=json.loads(PHYS.read_text())
    w=json.loads(WIN.read_text())
    assert p["status"]=="accepted_strict_local_schema"
    assert p["production_INT4_RSP_kernel_with_full_group_PI_executed"]
    assert p["256_token_hot_KV_plus_prefetch_simultaneously_allocated"]
    assert p["prefetch_reserved_bytes"]==262144
    assert p["prefetch_actual_tiled_transfer_verified"] is False
    hp=p["physical_256kv_sampled_heap"]
    g3_free=hp["observed_min_remaining_bytes"]
    if g3_free!=2177480:raise ValueError("unexpected physical G3 free-heap evidence")
    rate=p["physical_pi_transfer_rate_decimal_MBps"]
    winresults={r["arch"]["shared_ffn_hidden"]:r for r in w["results"]}
    if set(winresults)!={1792,2048} or not w["all_trainer_source_files_verifiably_pinned"]:
        raise RuntimeError("Windows matched checkpoint/source integrity unavailable")
    control={"name":"G3","ffn_hidden":2304,"param_count_approx":21000000,
             "group_bytes":4227072,"streamed_bytes_per_token":10567680,
             "fineweb_nll_exploratory":3.7599,"persona_legacy":None,
             "model_cartridge_bytes":None,
             "data_verification":"prior separately verified 80k control"}
    arms=[control]
    for ffn in (1792,2048):
        j=winresults[ffn]
        a=j["arch"]
        if not (a["n_groups"]==2 and a["n_physical_layers"]==2 and a["loops"]==3
                and a["d_model"]==512 and a["kv_share_loops"]==True
                and a["use_moe"]==False and a["use_engram"]==False
                and j["tokens"]==655360000 and all(j["checks"].values())):
            raise RuntimeError("new Windows arms not matched")
        arms.append({"name":"G8" if ffn==1792 else "G9","ffn_hidden":ffn,
                     "param_count_approx":j["params"],
                     "group_bytes":one_group_bytes(j["rdram"]),
                     "streamed_bytes_per_token":j["pi_stream"]["bytes_per_token"],
                     "fineweb_nll_exploratory":j["fineweb_nll_exploratory"],
                     "persona_legacy":j["persona_legacy_heldout_score"],
                     "model_cartridge_bytes":j["model_cartridge_bytes"],
                     "data_verification":"fresh 6 files/tokenizer/persona/final/latest SHA on WRX80"})
    for row in arms:
        row["bus_only_upper_tok_s_if_same_PI_rate"]=round(
            bus_ceiling_tok_s(rate,row["streamed_bytes_per_token"]),6)
        row["assumed_bytes_per_token"]=row["streamed_bytes_per_token"]
        delta=control["group_bytes"]-row["group_bytes"]
        row["physical_256KiB_prefetch_heap_measurement_available"]=row["name"]=="G3"
        row["estimated_free_heap_if_only_core_group_size_differs"]=g3_free+delta
        row["projected_heap_after_scenario_1230000B_safety_reserve"]=g3_free+delta-SPEED_SAFETY_FREE_RESERVE
        row["full_real_decoder_memory_and_speed_verified"]=False
        row["legacy_validation_independent"]=False
        row["meets_1point5_tok_s_bus_only"]=row["bus_only_upper_tok_s_if_same_PI_rate"]>=1.5
    names=[r["name"] for r in arms]
    if names!=["G3","G8","G9"]:raise RuntimeError("comparison includes wrong arms")
    return {
        "schema":"t64-g3-g8-g9-n64-physical-anchored-conditional-frontier-v1",
        "native_console_full_INT4_group_overlap_and_256_hot_kv_measured_G3":True,
        "native_console_actual_model_decoder_measured":False,
        "native_console_core_source_real_trained_weights":False,
        "G8_G9_real_on_N64_measured":False,
        "measured_G3_PI_MBps":rate,
        "real_G3_heap_free_bytes_with_256KiB_prefetch":g3_free,
        "physical_N64_total_RAM_bytes":RDRAM_PHYSICAL,
        "heap_safety_reserve_bytes_scenario_not_owner_final_approval":SPEED_SAFETY_FREE_RESERVE,
        "small_prefetch_is_allocation_only_no_real_tiled_schedule":True,
        "comparability":"matched G3/G8/G9 80k token budget; G8/G9 frozen source checks fresh; 4.2MB synthetic G3 PI rate may not generalize to all widths",
        "trained_models":arms,
        "priority":"measure real tiled 128KiB/256KiB PI prefetch with deployed INT4 kernels, full decoder peak including tokenizer/attention/UI, then native tokens/sec",
        "no_unsafe_promotion":True
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.output.is_symlink():raise SystemExit("create-only output occupied")
    report=build()
    with args.output.open("x") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    for row in report["trained_models"]:
        print(row["name"],"exploratory NLL",row["fineweb_nll_exploratory"],
              "PI-only upper",row["bus_only_upper_tok_s_if_same_PI_rate"],
              "heap reserve projected",row["estimated_free_heap_if_only_core_group_size_differs"])
if __name__=="__main__":main()
