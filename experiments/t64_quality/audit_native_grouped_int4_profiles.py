#!/usr/bin/env python3
"""Independent strict replay of G3 real-console INT4/PI and heap evidence.

No console/serial access. Validates unique ROM/SRAM identity, 32-KiB SRAM
DONE and CRC, group correctness and production INT4 output signatures via
the isolated project-specific strict verifier. Compares the unflushed negative
control, corrected queue-flush positive control and 256KiB memory variant.
"""
from __future__ import annotations
import argparse, json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from verify_grouped_stream_physical import verify,read_crc_checked_payload,attributes,exactly
ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware")
IDS=("4a0c7b00dcd1","535af8ebfaba","27b0ca79b878","84350145a63b")
EXPECTED_FLUSH=(False,True,True,True)
EXPECTED_PREFETCH=(2113536,2113536,2113536,262144)

def run():
    summaries=[]
    asset_hashes=[]
    group_sig=[]
    for i,(short,flushed,reserved) in enumerate(zip(IDS,EXPECTED_FLUSH,EXPECTED_PREFETCH)):
        folder=ROOT/("grouped_pi_g3_"+short)
        rom=folder/("G3-Grouped-PI-"+short+".z64")
        sram=folder/"physical_capture1"/"telemetry.sav"
        manifest=folder/"manifest.json"
        result=verify(rom,sram,manifest)
        if (result.get("status")!="accepted_strict_local_schema" or
            result["observed_dom1_pi_register_profile"]!="5/7/15/1" or
            result.get("production_INT4_RSP_kernel_with_full_group_PI_executed") is not True or
            result.get("rspq_explicit_flush_verified") is not flushed or
            result.get("prefetch_reserved_bytes")!=reserved):
            raise RuntimeError("strict N64 guest/ROM/INT4 attribution failed: "+short)
        payload,_=read_crc_checked_payload(sram.read_bytes())
        rows=payload.splitlines()
        samples=exactly(rows,"T64BENCH,G3_INT4_PI,",3)
        individual=[]
        for row in samples:
            pi=int(row["pi_only_wall_ticks"])
            rsp=int(row["rsp_only_ticks"])
            concurrent=int(row["concurrent_wall_ticks"])
            ratio=concurrent/(pi+rsp)
            if (row["solo_output_sig"]!=row["concurrent_output_sig"] or
                row["solo_group_sig"]!=row["concurrent_group_sig"] or
                row["integrity"]!="1" or concurrent<=0 or pi<=0 or rsp<=0):
                raise ValueError("INT4 produced incorrect outputs or invalid time")
            individual.append({"sample":int(row["sample"]),"pi_only_ticks":pi,
                               "int4_only_ticks":rsp,"concurrent_ticks":concurrent,
                               "overlap_ratio":round(ratio,8)})
        if sorted(v["sample"] for v in individual)!=[0,1,2]:
            raise ValueError("missing or duplicate samples")
        alloc=result.get("physical_256kv_sampled_heap")
        summaries.append({
            "build_id":result["rom_build_id"],"ROM_SHA256":result["rom_sha256"],
            "SRAM_SHA256":result["sram_sha256"],"rspq_flush":flushed,
            "prefetch_reserved_bytes":reserved,
            "measured_PI_MBps":result["physical_pi_transfer_rate_decimal_MBps"],
            "median_concurrent_over_serial_ratio":round(statistics.median(v["overlap_ratio"] for v in individual),8),
            "heap_min_free_bytes":alloc["observed_min_remaining_bytes"] if alloc else None,
            "heap_peak_used_bytes":alloc["observed_peak_used_bytes"] if alloc else None,
            "all_production_INT4_outputs_match":True,
            "samples":individual})
    unflushed,flushed,full,tiled=summaries
    if not unflushed["median_concurrent_over_serial_ratio"]>.99:
        raise ValueError("expected no-flush negative control was not reproduced")
    if (not flushed["median_concurrent_over_serial_ratio"]<.91 or
        not full["median_concurrent_over_serial_ratio"]<.91 or
        not tiled["median_concurrent_over_serial_ratio"]<.91):
        raise ValueError("RSPQ flush overlap improvement absent")
    if not (full["heap_min_free_bytes"]==326088 and tiled["heap_min_free_bytes"]==2177480):
        raise ValueError("heap control and small-prefetch observation unexpected")
    recovered=tiled["heap_min_free_bytes"]-full["heap_min_free_bytes"]
    if recovered!=EXPECTED_PREFETCH[2]-EXPECTED_PREFETCH[3]:
        raise ValueError("heap headroom delta inconsistent with reservation")
    return {
        "schema":"t64-real-console-int4-and-prefetch-replay-four-builds-v1",
        "physical_console":"N64 Expansion Pak / SC64 2.20.2",
        "all_four_ROM_SRAM_payloads_independently_verified":True,
        "full_int4_GEMV_4MiB_group_overlap_accepted":True,
        "samples_per_build":3,
        "old_full_prefetch_bytes":EXPECTED_PREFETCH[2],
        "new_reserved_prefetch_bytes":EXPECTED_PREFETCH[3],
        "free_heap_recovered_bytes":recovered,
        "actual_tiled_prefetch_or_attention_decoder_measured":False,
        "real_token_generation_rate_measured":False,
        "no_flush_negative_control_concurrent_ratio":unflushed["median_concurrent_over_serial_ratio"],
        "with_flush_full_prefetch_concurrent_ratio":full["median_concurrent_over_serial_ratio"],
        "with_flush_small_reserve_concurrent_ratio":tiled["median_concurrent_over_serial_ratio"],
        "source_replays":summaries
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists() or a.output.is_symlink():
        raise SystemExit("create-only output exists")
    d=run()
    with a.output.open("x") as f:
        json.dump(d,f,sort_keys=True,indent=2);f.write("\n")
    print("FOUR_PHYSICAL_BUILDS_REVERIFIED","recovered",d["free_heap_recovered_bytes"],
          "ratio",d["with_flush_small_reserve_concurrent_ratio"])
if __name__=="__main__":
    main()
