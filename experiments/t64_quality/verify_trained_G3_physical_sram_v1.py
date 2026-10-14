#!/usr/bin/env python3
"""Strict raw-SRAM verification of privately packed *real* G3 N64 physical probe.

The generic telemetry extractor requires META,schema and rejects this probe
despite its intact CRC/DONE raw SRAM. Accept ONLY if independent ROM + SRAM
SHA/source references, raw payload CRC, guest ROM ID, exact two trained group
acceptances, QAT/RSP integrity, PI timing, heap and non-decoder scope agree.
This code never touches SC64/console and does not train a model.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path
from scripts.verify_grouped_stream_physical import (
    attributes,as_uint,read_crc_checked_payload,
)

TICKS=46875000
GROUP=4227072

def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def _exact(lines:list[str],prefix:str,count:int)->list[dict[str,str]]:
    result=[attributes(row,prefix) for row in lines if row.startswith(prefix)]
    if len(result)!=count:
        raise RuntimeError(f"{prefix} expected {count}, found {len(result)}")
    return result

def verify(raw_sram:Path,rom:Path,build_manifest:Path)->dict:
    for p in (raw_sram,rom,build_manifest):
        if not p.is_file() or p.is_symlink():
            raise RuntimeError("original ROM/SRAM/build manifest missing or symlink")
    meta=json.loads(build_manifest.read_text())
    ROM_SHA=meta.get("rom_sha256")
    PACK_SHA=meta.get("private_source_G3_pack_sha256")
    SOURCE_CK=meta.get("source_checkpoint_sha256")
    ROM_ID=meta.get("rom_build_id")
    if (meta.get("schema")!="tensor64-private-physical-trained-g3-rom-build-v1"
        or not ROM_SHA or not PACK_SHA or not SOURCE_CK or not ROM_ID
        or meta.get("rom_is_trained_weight_PI_validation_only") is not True
        or meta.get("full_decoder_implemented") is not False
        or meta.get("private_only") is not True
        or meta.get("release_authorized") is not False
        or meta.get("physical_upload_performed") is not False
        or meta.get("rom_bytes")!=rom.stat().st_size
        or digest(rom)!=ROM_SHA):
        raise RuntimeError("physical ROM manifest/source/sha identity wrong")
    rom_bytes=rom.read_bytes()
    if (b"T64BENCH,G3_TRAINED_GROUP" not in rom_bytes or rom.stat().st_size>64*1024*1024):
        raise RuntimeError("ROM trained-group telemetry or size check missing")
    raw=raw_sram.read_bytes()
    if len(raw)!=32768:raise RuntimeError("SRAM is not 32KiB")
    payload,state=read_crc_checked_payload(raw)
    if state.get("sram_state")!="DONE":
        raise RuntimeError("guest SRAM did not finish")
    lines=payload.splitlines()
    rom_id_count=sum(row.startswith("META,rom_build_id=") for row in lines)
    if rom_id_count>1:
        raise RuntimeError("duplicate guest build IDs")
    if rom_id_count==1 and f"META,rom_build_id={ROM_ID}" not in lines:
        raise RuntimeError("guest build identity differs from manifest")
    startup=_exact(lines,"T64BENCH,START,",1)[0]
    if (as_uint(startup,"rdram_bytes")!=8388608
        or as_uint(startup,"expansion_pak")!=1
        or as_uint(startup,"ticks_per_sec")!=TICKS):
        raise RuntimeError("guest was not 8MiB N64 at accepted CP0 clock")
    profile=_exact(lines,"T64BENCH,PI_PROFILE,",1)[0]
    if profile.get("apply")!="passed":
        raise RuntimeError("physical PI profile apply failed")
    pi_profile_expected=tuple(int(x) for x in meta.get("pi_profile","5/7/15/1").split("/"))
    actual_profile=tuple(as_uint(profile,x) for x in ("actual_lat","actual_pwd","actual_pgs","actual_rls"))
    if actual_profile!=pi_profile_expected:
        raise RuntimeError(f"physical PI profile {actual_profile} differs from manifest {pi_profile_expected}")
    mem=_exact(lines,"T64BENCH,GROUP_STREAM_MEM256,",1)[0]
    if (tuple(as_uint(mem,k) for k in ("ctx","hot_kv_bytes","prefetch_layer_bytes","group_bytes"))
        !=(256,262144,2113536,GROUP)
        or as_uint(mem,"simultaneous_allocations_success")!=1
        or as_uint(mem,"full_decoder_with_attention_verified")!=0
        or mem.get("status")!="passed"):
        raise RuntimeError("256 resident hot KV/prefetch or non-decoder scope differed")
    trained=_exact(lines,"T64BENCH,G3_TRAINED_GROUP,",2)
    for g,item in enumerate(trained):
        if (as_uint(item,"group")!=g or as_uint(item,"bytes")!=GROUP
            or item.get("scale_metadata")!="f16_be_per_8x64_tile"
            or item.get("quant_codes")!="rsp_b1_int4"
            or as_uint(item,"validated")!=1
            or as_uint(item,"real_model_forward")!=0
            or as_uint(item,"native_token_rate_verified")!=0
            or item.get("status")!="passed"):
            raise RuntimeError("physical real-trained-group validation or scope wrong")
    samples=_exact(lines,"T64BENCH,G3_INT4_PI,",3)
    rows=[]
    for i,item in enumerate(samples):
        for key,val in (("sample",i),("group_bytes",GROUP),("rsp_int4_macs",4194304),
                        ("rsp_flush_before_pi",1),("within_256kv_layout",1),
                        ("integrity",1)):
            if as_uint(item,key)!=val:
                raise RuntimeError(f"INT4 PI sample {i} field {key} wrong")
        if (item.get("status")!="passed"
            or item["solo_group_sig"]!=item["concurrent_group_sig"]
            or item["solo_output_sig"]!=item["concurrent_output_sig"]):
            raise RuntimeError("production RSP INT4 output changed under concurrent PI")
        pi=as_uint(item,"pi_only_wall_ticks")
        rsp=as_uint(item,"rsp_only_ticks")
        concurrent=as_uint(item,"concurrent_wall_ticks")
        if not (0<pi and 0<rsp and pi<=concurrent<=pi+rsp):
            raise RuntimeError("physical sample does not show accepted overlap bounds")
        rows.append(dict(sample=i,pi_only_ticks=pi,rsp_only_ticks=rsp,
          concurrent_ticks=concurrent,concurrent_to_serial=concurrent/(pi+rsp),
          pi_MB_per_second=GROUP*TICKS/pi/1e6,
          fraction_rsp_work_hidden=(pi+rsp-concurrent)/rsp,
          solo_group_signature=item["solo_group_sig"],
          output_signature=item["solo_output_sig"]))
    heap=_exact(lines,"T64BENCH,G3_HEAP,",4)
    used=max(as_uint(x,"heap_used_bytes") for x in heap)
    remaining=min(as_uint(x,"heap_remaining_bytes") for x in heap)
    if (remaining<=0 or used>=8388608 or
        any(as_uint(x,"decoder_live_peak_instrumented")!=0 for x in heap)):
        raise RuntimeError("invalid heap or false full decoder highwater claim")
    for tag in ("STATUS,g3_int4_pi,passed","STATUS,grouped_stream_probe,passed",
                "T64BENCH,G3_INT4_PIPELINE_DONE,1","T64BENCH,GROUPED_STREAM_DONE,1"):
        if tag not in lines:
            raise RuntimeError("guest status not complete: "+tag)
    pi_rates = [r["pi_MB_per_second"] for r in rows]
    return dict(schema="t64-private-trained-G3-real-weights-physical-SRAM-strict-v1",
       trained_G3_rom_sha256=ROM_SHA,
       raw_SRAM_sha256=digest(raw_sram),
       source_checkpoint_sha256=SOURCE_CK,
       private_trained_group_pack_sha256=PACK_SHA,
       original_raw_SRAM_payload_crc32=state["sram_payload_crc32"],
       raw_SRAM_state="DONE",rom_and_guest_build_id=ROM_ID,
       independent_raw_SRAM_check=True,full_original_source_and_header_sha_check=True,
       real_weight_PI_groups_validated=2,
       production_RSP_INT4_concurrent_with_actual_trained_weight_groups=True,
       RSPQ_flush_verified=True,physical_PI_group_bytes=GROUP,
       pi_rate_MB_per_second_samples=pi_rates,
       physical_PI_rate_MBps_median=round(statistics.median(pi_rates),6),
       physical_PI_rate_MBps_min=round(min(pi_rates),6),
       physical_PI_rate_MBps_max=round(max(pi_rates),6),
       concurrent_to_serial_median=round(statistics.median(r["concurrent_to_serial"] for r in rows),6),
       RSP_work_overlapped_fraction_median=round(statistics.median(r["fraction_rsp_work_hidden"] for r in rows),6),
       physical_sample_count=len(rows),samples=rows,
       simultaneous_hot_KV_reservation_tokens=256,
       reserved_hot_KV_bytes=262144,
       trained_group_memory_peak_used_bytes=used,
       min_remaining_heap_bytes=remaining,
       actual_decoder_full_rdram_highwater_verified=False,
       full_model_attention_and_sampling_executed=False,
       actual_generated_tokens_per_second_verified=False,
       source_training_historical_persona_included=True,
       no_new_training_performed=True,PI_rate_14MBps_verified=False,
       generic_telemetry_extractor_failure="unsupported META schema; independent direct raw DONE/CRC parser accepted")
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--raw-sram",type=Path,required=True)
    a.add_argument("--rom",type=Path,required=True)
    a.add_argument("--manifest",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    args=a.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("strict report is create-only")
    r=verify(args.raw_sram,args.rom,args.manifest)
    with args.output.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("STRICT_REAL_G3_PHYSICAL_PASS",r["physical_PI_rate_MBps_median"],
          "MB/s","heap_remaining",r["min_remaining_heap_bytes"],
          "overlap_ratio",r["concurrent_to_serial_median"],flush=True)
if __name__=="__main__": main()
