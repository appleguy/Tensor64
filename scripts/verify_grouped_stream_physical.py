#!/usr/bin/env python3
"""Strict, separate schema-v1 verifier for physical Tensor64 G3 group streaming.

It verifies original 32KiB SRAM T64HW02 header, DONE state, CRC32, reserved
trailer exclusion, exact ROM SHA and unique guest/build-ID correspondence,
then requires all expected PI transfer, RDRAM allocation and reuse events.

The generic extractor intentionally does not support this new experiment's
META schema. Do not treat its exit 2 as passing that generic schema.
This verifier is independent and narrow; it does NOT establish full decoder
RDRAM fit, ROM actual model bytes, RSP efficiency or generated tokens/sec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import struct
import zlib
try: from scripts import t64_compact_log as compact_log
except ImportError: import t64_compact_log as compact_log

MAGIC=b"T64HW02\x00"
DONE=0x444F4E45
IMAGE_BYTES=32768
PAYLOAD_START=32
TRAILER_JOURNAL_START=IMAGE_BYTES-64-608-64-64
TRAILER_LIVE_START=IMAGE_BYTES-64
GROUPS=2
PASSES=3
GROUP_BYTES=4227072
CHUNK_BYTES=131072
TOTAL_BYTES=GROUPS*GROUP_BYTES
TOTAL_READS=GROUPS*((GROUP_BYTES+CHUNK_BYTES-1)//CHUNK_BYTES)

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def read_crc_checked_payload(image:bytes,build=None)->tuple[str,dict]:
    """Return the CRC-checked payload text. A production ROM (X5V6_PROD) sends compact `R,<id>,...` records; `build`
    (or env T64_COMPACT_BUILD) names the build dir whose staged source holds their formats, and they are decoded here
    into the same text a debug build writes. Payloads without compact records need no build."""
    if len(image)!=IMAGE_BYTES or image[:8]!=MAGIC:
        raise ValueError("SRAM missing complete T64HW02 32KiB envelope")
    length,crc,marker,seq,hz,reserved=struct.unpack(">6I",image[8:32])
    if marker!=DONE or seq<=0 or hz<45000000 or hz>50000000:
        raise ValueError("SRAM not complete DONE or clock/sequence invalid")
    end=TRAILER_JOURNAL_START if reserved>=2 else TRAILER_LIVE_START
    if length<=0 or PAYLOAD_START+length>end:
        raise ValueError("SRAM payload overlaps trailer or empty")
    b=image[PAYLOAD_START:PAYLOAD_START+length]
    if zlib.crc32(b)&0xffffffff!=crc:
        raise ValueError("SRAM payload CRC32 mismatch")
    text=b.decode("utf-8")
    if "\x00" in text or not text.endswith("\n"):
        raise ValueError("telemetry payload includes null or partial final line")
    compact=re.search(r"^R,[0-9a-f]{4}(,|$)",text,re.M) is not None
    if compact:
        build=build or os.environ.get("T64_COMPACT_BUILD")
        if not build:
            raise ValueError("payload has compact records; pass build= (or set T64_COMPACT_BUILD) to decode them")
        text=compact_log.decode_payload(text,compact_log.load_table(build))
    return text,{"sram_state":"DONE","sram_payload_crc32":f"{crc:08x}",
                 "sram_payload_bytes":length,"sram_sequence":seq,
                 "ticks_per_second":hz,"trailer_layout":reserved}

def attributes(row:str,prefix:str)->dict[str,str]:
    if not row.startswith(prefix):
        raise ValueError("unexpected telemetry record type")
    out={}
    for field in row[len(prefix):].split(","):
        key,sep,value=field.partition("=")
        if not sep or not key or key in out:
            raise ValueError("invalid/duplicate telemetry attribute")
        out[key]=value
    return out

def exactly(rows:list[str],prefix:str,count:int)->list[dict[str,str]]:
    matches=[r for r in rows if r.startswith(prefix)]
    if len(matches)!=count:
        raise ValueError(f"expected exactly {count} records of {prefix}, found {len(matches)}")
    return [attributes(row,prefix) for row in matches]

def as_uint(d:dict[str,str],key:str)->int:
    value=int(d[key],0)
    if value<0 or value>(1<<64)-1:raise ValueError("integer field out of bounds")
    return value

def verify_events(payload:str,build_id:str,clock_hz:int,expected_pi_profile:str|None=None,required_memory256:bool=False,required_pi_sp:bool=False,required_rsp_compute:bool=False,required_full_int4:bool=False,required_heap_samples:bool=False,required_prefetch_bytes:int=2113536)->dict:
    rows=payload.splitlines()
    if rows.count("META,rom_build_id="+build_id)!=1:
        raise ValueError("ROM/guest unique build-ID association mismatch")
    if any(r.startswith(("ERROR,","T64BENCH,GROUP_STREAM_FAIL,")) for r in rows):
        raise ValueError("guest explicitly reported a failure")
    if rows.count("STATUS,grouped_stream_probe,passed")!=1 or rows.count("T64BENCH,GROUPED_STREAM_DONE,1")!=1:
        raise ValueError("guest omitted terminal status and success event")
    profile_rows=exactly(rows,"META,hardware_profile_capture=runtime_registers_v2,",1)
    profile=profile_rows[0]
    observed_pi="/".join(str(as_uint(profile,key)) for key in
                        ("dom1_lat","dom1_pwd","dom1_pgs","dom1_rls"))
    if expected_pi_profile is not None:
        if observed_pi!=expected_pi_profile:
            raise ValueError("physical DOM1 registers differ from compiled profile")
        applied=exactly(rows,"T64BENCH,PI_PROFILE,",1)[0]
        if applied.get("apply")!="passed":
            raise ValueError("PI profile was not successfully applied")
    setup=exactly(rows,"T64BENCH,GROUP_STREAM_SETUP,",1)[0]
    if (setup.get("model")!="G3" or as_uint(setup,"groups")!=GROUPS
        or as_uint(setup,"layers_per_group")!=2
        or as_uint(setup,"recurrent_passes")!=PASSES
        or as_uint(setup,"group_bytes")!=GROUP_BYTES
        or as_uint(setup,"asset_bytes")<TOTAL_BYTES
        or as_uint(setup,"memory_expanded")!=1
        or as_uint(setup,"read_only")!=1):
        raise ValueError("G3 group layout/asset geometry unexpected")
    memory=exactly(rows,"T64BENCH,GROUP_STREAM_MEMORY,",1)[0]
    if (as_uint(memory,"requested_group_bytes")!=GROUP_BYTES
        or as_uint(memory,"contiguous_group_allocation_success")!=1
        or as_uint(memory,"combined_resident_group_plus_readback_slabs_fit")!=1
        or as_uint(memory,"slab_count")!=2
        or as_uint(memory,"slab_bytes_each")!=CHUNK_BYTES
        or as_uint(memory,"deployed_group_plus_prefetch_layout_verified")!=0):
        raise ValueError("grouped memory allocation status unexpected")
    mem256_rows=exactly(rows,"T64BENCH,GROUP_STREAM_MEM256,",1)
    mem256=mem256_rows[0]
    if required_memory256:
        expect={"ctx":256,"hot_kv_bytes":262144,
                "prefetch_layer_bytes":required_prefetch_bytes,"resident_meta_bytes":28672,
                "activation_scratch_bytes":65536,"group_bytes":GROUP_BYTES,
                "two_dma_slabs_bytes":2*CHUNK_BYTES,
                "simultaneous_allocations_success":1,
                "full_decoder_with_attention_verified":0}
        if (required_prefetch_bytes not in (131072,262144,524288,2113536) or
            ("small_prefetch_is_allocation_only" in mem256 and
             as_uint(mem256,"small_prefetch_is_allocation_only")!=1)):
            raise ValueError("prefetch allocation profile invalid or overclaimed")
        if any(as_uint(mem256,k)!=v for k,v in expect.items()) or mem256.get("status")!="passed":
            raise ValueError("physical 256-token grouped allocation geometry/status mismatch")
    elif mem256.get("enabled")!="0":
        raise ValueError("non-MEM256 capture missing disabled control marker")
    if required_pi_sp:
        if (rows.count("STATUS,grouped_pi_sp,passed")!=1
            or rows.count("T64BENCH,GROUPED_PI_SP_DONE,1")!=1):
            raise ValueError("missing group-context physical PI+SP success")
        setup_sp=exactly(rows,"PI_SP_CONTENTION_SETUP,",1)[0]
        if as_uint(setup_sp,"buffer_alignment")!=0:
            raise ValueError("SP-DMA input not aligned")
        overlap=exactly(rows,"PI_SP_CONTENTION,",30)
        seen=set()
        signatures={}
        for row in overlap:
            mode=row.get("mode")
            level,sample=as_uint(row,"level"),as_uint(row,"sample")
            if mode not in {"pi_only","sp_dma_only","pi_plus_sp_dma"}:
                raise ValueError("invalid SP-DMA comparison mode")
            if level not in (0,1) or sample>=5 or (level,sample,mode) in seen:
                raise ValueError("missing or repeated SP-DMA evidence")
            seen.add((level,sample,mode))
            expect_bytes=(4096,16384)[level]
            expect_repeats=(8,32)[level]
            if (as_uint(row,"pi_bytes")!=expect_bytes or
                as_uint(row,"rsp_repeats")!=expect_repeats or
                as_uint(row,"sp_bytes")!=expect_repeats*16*32 or
                as_uint(row,"wall_ticks")<=0):
                raise ValueError("invalid PI+SP workload size or measured time")
            if mode=="pi_only":
                if as_uint(row,"pi_ticks")<=0 or as_uint(row,"guard_ok")!=1:
                    raise ValueError("bad PI-only guard/timing")
            elif mode=="sp_dma_only":
                if as_uint(row,"sp_ticks")<=0:
                    raise ValueError("bad SP-only timing")
            else:
                if (as_uint(row,"sp_drain_ticks")<=0 or
                    as_uint(row,"guard_ok")!=1):
                    raise ValueError("bad simultaneous PI+SP guard/timing")
            if mode!="sp_dma_only":
                signatures[(level,sample,mode)]=row["signature"]
        for level in range(2):
            for sample in range(5):
                if (signatures.get((level,sample,"pi_only"))!=
                    signatures.get((level,sample,"pi_plus_sp_dma"))):
                    raise ValueError("simultaneous PI+SP DMA corrupted PI payload")
    elif any(r.startswith("T64BENCH,GROUPED_PI_SP_DONE,") for r in rows):
        raise ValueError("unexpected PI+SP test in non-overlap capture")
    if required_rsp_compute:
        if not required_pi_sp:
            raise ValueError("RSP compute requires grouped PI+SP admission")
        oracle=exactly(rows,"T64BENCH,GROUP_RSP_COMPUTE_ORACLE,",1)[0]
        if oracle.get("passed")!="1" or oracle.get("kernel")!="q16_matvec" or oracle.get("actual_INT4_decoder_compute")!="0":
            raise ValueError("RSP compute missing CPU accuracy oracle")
        if (rows.count("STATUS,grouped_rsp_compute_pi,passed")!=1 or
            rows.count("T64BENCH,GROUPED_RSP_COMPUTE_PI_DONE,1")!=1):
            raise ValueError("physical Q16 RSP+PI completion missing")
        rows_q16=exactly(rows,"T64BENCH,GROUP_RSP_COMPUTE_PI,",5)
        samples_seen=set()
        for r in rows_q16:
            sample=as_uint(r,"sample")
            if (sample>=5 or sample in samples_seen or
                as_uint(r,"pi_bytes")!=16384 or
                as_uint(r,"rsp_q16_transforms")!=1024 or
                any(as_uint(r,k)<=0 for k in
                    ("pi_only_ticks","rsp_only_ticks","concurrent_ticks","rsp_drain_ticks")) or
                r.get("source_sig")!=r.get("concurrent_sig") or
                as_uint(r,"guard_ok")!=1 or as_uint(r,"match")!=1):
                raise ValueError("Q16 RSP+PI sample invalid or missing")
            samples_seen.add(sample)
    elif any(row.startswith("T64BENCH,GROUP_RSP_COMPUTE_PI,") for row in rows):
        raise ValueError("unexpected Q16 compute in non-compute build")
    if required_full_int4:
        if not required_memory256:
            raise ValueError("full INT4 grouped test requires 256 hot KV layout")
        if rows.count("STATUS,g3_int4_pi,passed")!=1 or rows.count("T64BENCH,G3_INT4_PIPELINE_DONE,1")!=1:
            raise ValueError("physical INT4 full-group pipeline missing PASS")
        full=exactly(rows,"T64BENCH,G3_INT4_PI,",3)
        seen=set()
        flush_values={x.get("rsp_flush_before_pi") for x in full}
        if len(flush_values)!=1 or flush_values not in ({None},{"1"}):
            raise ValueError("ambiguous or invalid RSPQ flush status in full INT4 capture")
        observed_flush=flush_values=={"1"}
        for x in full:
            sample=as_uint(x,"sample")
            expected={"group_bytes":GROUP_BYTES,"int4_rows":32,"int4_k":64,
                     "int4_repeats":2048,"rsp_int4_macs":4194304,
                     "integrity":1,"within_256kv_layout":1}
            if (sample>=3 or sample in seen or x.get("status")!="passed" or
                any(as_uint(x,k)!=v for k,v in expected.items()) or
                any(as_uint(x,k)<=0 for k in
                     ("rsp_only_ticks","pi_only_wall_ticks","pi_only_dma_ticks",
                      "concurrent_wall_ticks","concurrent_pi_dma_ticks")) or
                x.get("solo_group_sig")!=x.get("concurrent_group_sig") or
                x.get("solo_output_sig")!=x.get("concurrent_output_sig")):
                raise ValueError("grouped production INT4 kernel overlap incomplete or invalid")
            seen.add(sample)
    elif any(r.startswith("T64BENCH,G3_INT4_PI,") for r in rows):
        raise ValueError("unrequested full INT4 overlap records")
    sampled_heap=None
    if required_heap_samples:
        points=exactly(rows,"T64BENCH,G3_HEAP,",4)
        wanted={"startup_before_buffers","full_256kv_prefetch_and_group_alive",
                "int4_fixture_and_rsp_block_alive","int4_pipeline_complete_before_release"}
        observed={p["stage"] for p in points}
        if observed!=wanted:
            raise ValueError("physical heap sample checkpoint set incomplete")
        for p in points:
            total=as_uint(p,"heap_total_bytes")
            used=as_uint(p,"heap_used_bytes")
            rem=as_uint(p,"heap_remaining_bytes")
            if (used>total or used+rem!=total or
                as_uint(p,"malloc_inuse_bytes")>as_uint(p,"malloc_arena_bytes") or
                p.get("decoder_live_peak_instrumented")!="0"):
                raise ValueError("physical heap sample out of bounds")
        sampled_heap={"observed_peak_used_bytes":max(as_uint(p,"heap_used_bytes") for p in points),
                      "observed_min_remaining_bytes":min(as_uint(p,"heap_remaining_bytes") for p in points),
                      "heap_total_bytes_at_last_sample":as_uint(points[-1],"heap_total_bytes"),
                      "actual_complete_decoder_peak_verified":False}
    elif any(row.startswith("T64BENCH,G3_HEAP,") for row in rows):
        raise ValueError("unexpected heap sample in non-heap-audited ROM")
    if not required_full_int4:observed_flush=None
    group_rows=exactly(rows,"T64BENCH,GROUP_STREAM_GROUP,",GROUPS)
    group_seen=set()
    ticks=0
    group_hashes={}
    for row in group_rows:
        g=as_uint(row,"group")
        if (g>=GROUPS or g in group_seen or as_uint(row,"bytes")!=GROUP_BYTES
            or row.get("status")!="passed"
            or as_uint(row,"distinct_weight_group")!=1):
            raise ValueError("group record geometry/identity invalid")
        group_seen.add(g)
        tick=as_uint(row,"pi_issue_completion_ticks")
        if tick==0:raise ValueError("missing PI clock ticks")
        ticks+=tick
        group_hashes[g]=row["sample_checksum"]
    if group_seen!=set(range(GROUPS)) or len(set(group_hashes.values()))!=GROUPS:
        raise ValueError("group records missing or duplicate weight signatures")
    reuse=exactly(rows,"T64BENCH,GROUP_STREAM_REUSE,",GROUPS*PASSES)
    seen=set()
    for row in reuse:
        g,p=as_uint(row,"group"),as_uint(row,"pass")
        if (g>=GROUPS or p>=PASSES or (g,p) in seen
            or as_uint(row,"extra_pi_reads")!=0
            or row.get("resident_hash")!=group_hashes.get(g)
            or row.get("expected_hash")!=group_hashes.get(g)
            or row.get("status")!="passed"):
            raise ValueError("resident pass evidence missing/mismatched")
        seen.add((g,p))
    if len(seen)!=GROUPS*PASSES:
        raise ValueError("not every resident reuse pass verified")
    repeat=exactly(rows,"T64BENCH,GROUP_STREAM_REPEAT,",GROUPS)
    seen=set()
    for row in repeat:
        g=as_uint(row,"group")
        if (g>=GROUPS or g in seen
            or row.get("first")!=row.get("second")
            or row.get("status")!="passed"):
            raise ValueError("readback repeat verification invalid")
        seen.add(g)
    if seen!=set(range(GROUPS)):
        raise ValueError("not all groups have readback repeat checks")
    total=exactly(rows,"T64BENCH,GROUP_STREAM_TOTAL,",1)[0]
    if (total.get("model")!="G3" or total.get("status")!="passed"
        or as_uint(total,"distinct_groups")!=GROUPS
        or as_uint(total,"resident_recurrent_passes_only_modeled")!=PASSES
        or as_uint(total,"bytes")!=TOTAL_BYTES
        or as_uint(total,"reads")!=TOTAL_READS
        or as_uint(total,"pi_ticks")!=ticks
        or as_uint(total,"physical_pi_only")!=1
        or as_uint(total,"no_attention_rsp_cpu_or_kv")!=1
        or as_uint(total,"no_generated_tokens_per_second_claim")!=1):
        raise ValueError("aggregate physical G3 PI counters invalid")
    stated=as_uint(total,"rate_millidecimalMBps")
    computed=(TOTAL_BYTES*clock_hz*1000)//ticks//1000000
    if stated!=computed:
        raise ValueError("guest MB/s arithmetic disagrees with measured PI ticks")
    return {
        "observed_dom1_pi_register_profile":observed_pi,
        "physical_pi_bytes_total":TOTAL_BYTES,
        "physical_pi_ticks_total":ticks,
        "physical_pi_read_count":TOTAL_READS,
        "physical_pi_transfer_rate_decimal_MBps":round(TOTAL_BYTES*clock_hz/ticks/1e6,6),
        "resident_group_bytes":GROUP_BYTES,
        "both_distinct_groups_verified":True,
        "three_passes_per_group_same_resident_bytes_verified":True,
        "two_readback_signatures_per_group_match":True,
        "256_token_hot_KV_plus_prefetch_simultaneously_allocated":required_memory256,
        "prefetch_reserved_bytes":required_prefetch_bytes if required_memory256 else None,
        "prefetch_actual_tiled_transfer_verified":False,
        "separate_physical_pi_sp_dma_contention_verified":required_pi_sp,
        "real_q16_rsp_vector_compute_concurrent_with_PI_verified":required_rsp_compute,
        "production_INT4_RSP_kernel_with_full_group_PI_executed":required_full_int4,
        "rspq_explicit_flush_verified":observed_flush,
        "physical_256kv_sampled_heap":sampled_heap,
        "full_decoder_runtime_fit_verified":False,
        "physical_cpu_rsp_inference_verified":False,
        "native_generated_tokens_per_second_verified":False,
    }

def verify(rom:Path,sram:Path,manifest:Path)->dict:
    meta=json.loads(manifest.read_text())
    if meta.get("schema")!="t64-grouped-stream-physical-build-v1" or meta.get("physical_upload_performed")!=False:
        raise ValueError("unexpected source manifest")
    if sha(rom)!=meta.get("rom_sha256"):
        raise ValueError("ROM SHA does not match build manifest")
    bid=meta["rom_build_id"]
    rombytes=rom.read_bytes()
    if (bid.encode() not in rombytes or rombytes[:4]!=bytes.fromhex("801f0705")
        or rombytes[0x3b:0x3e]!=b"NZL"):
        raise ValueError("ROM header and build-ID integrity failure")
    data=sram.read_bytes()
    text,env=read_crc_checked_payload(data)
    results=verify_events(text,bid,env["ticks_per_second"],
                          meta.get("requested_pi_dom1_profile"),
                          required_memory256=meta.get("grouped_memory256_test") is True,
                          required_pi_sp=meta.get("grouped_pi_sp_concurrent_test") is True,
                          required_rsp_compute=meta.get("grouped_rsp_compute_pi_test") is True,
                          required_full_int4=meta.get("grouped_full_int4_pi_test") is True,
                          required_heap_samples=meta.get("physical_heap_samples_required") is True,
                          required_prefetch_bytes=meta.get("prefetch_reservation_bytes",2113536))
    return {
        "schema":"t64-strict-g3-physical-pi-acceptance-v1",
        "status":"accepted_strict_local_schema",
        "generic_extractor_schema_supported":False,
        "generic_extractor_failure_note":"new G3 mode emitted no META schema; generic extractor exit 2; independent narrow verifier checks SRAM DONE/CRC/unique ROM ID and all G3 records",
        "rom_build_id":bid,
        "rom_sha256":meta["rom_sha256"],
        "sram_sha256":sha(sram),
        "source_g3_synthetic_weights":True,
        "sc64_serial":"SC64A9NQ69",
        "controller_firmware":"v2.20.2",
        "records_with_raw_text_or_token_ids_exported":False,
        **env,**results,
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rom",required=True,type=Path)
    p.add_argument("--sram",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit("create-only output exists")
    res=verify(args.rom,args.sram,args.manifest)
    with args.output.open("x") as f:
        json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    print("ACCEPTED_PHYSICAL_G3_PI",res["physical_pi_transfer_rate_decimal_MBps"],
          "MB/s; full decoder tok/s unverified",flush=True)
if __name__=="__main__":
    main()
