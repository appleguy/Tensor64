#!/usr/bin/env python3
"""Re-verify existing *raw* physical N64 INT4+PI captures, without using console.

Strictly checks ROM bytes, SRAM CRC, guest build ID, DONE journal, per-sample
INT4 output checksums, full G3 synthetic group streaming and heap evidence.
Never upload ROM or use SC64 hardware. Full LM decoder still unverified.
"""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path
from scripts.verify_grouped_stream_physical import (
    verify,read_crc_checked_payload,attributes,as_uint,
)
RECORDS=(
 ("no_flush","4a0c7b00dcd1","2026-10-12_physical_g3_production_int4_gemv_overlap_v1.json",False),
 ("explicit_rspq_flush","535af8ebfaba","2026-10-12_physical_g3_int4_rspq_flushed_v1.json",True),
 ("sampled_heap_256KV","27b0ca79b878","2026-10-12_physical_g3_int4_heap_highwater_v1.json",True),
)
REPO=Path(__file__).resolve().parents[2]

def reaudit(root:Path)->dict:
 out=[]
 for name,ident,note,expected_flush in RECORDS:
  d=root/("grouped_pi_g3_"+ident)
  rom=d/("G3-Grouped-PI-"+ident+".z64")
  sram=d/"physical_capture1"/"telemetry.sav"
  result=verify(rom,sram,d/"manifest.json")
  old=json.loads((REPO/"docs/research_notes"/note).read_text())
  for field in ("rom_sha256","sram_sha256","physical_pi_ticks_total","physical_pi_bytes_total"):
   if result[field]!=old[field]:
    raise RuntimeError("raw ROM/SRAM or total PI receipt differs: "+name+" "+field)
  if (not result["production_INT4_RSP_kernel_with_full_group_PI_executed"]
      or result["rspq_explicit_flush_verified"] is not expected_flush
      or result["full_decoder_runtime_fit_verified"]
      or result["native_generated_tokens_per_second_verified"]):
   raise RuntimeError("physical claim incorrectly broadened")
  raw,_=read_crc_checked_payload(sram.read_bytes())
  rows=[attributes(line,"T64BENCH,G3_INT4_PI,") for line in raw.splitlines()
        if line.startswith("T64BENCH,G3_INT4_PI,")]
  if len(rows)!=3:raise RuntimeError("missing G3 INT4 samples")
  samples=[]
  for row in rows:
   pi=as_uint(row,"pi_only_wall_ticks")
   rsp=as_uint(row,"rsp_only_ticks")
   concurrent=as_uint(row,"concurrent_wall_ticks")
   serial=pi+rsp
   if (row["solo_group_sig"]!=row["concurrent_group_sig"] or
       row["solo_output_sig"]!=row["concurrent_output_sig"] or
       as_uint(row,"rsp_int4_macs")!=4194304):
    raise RuntimeError("INT4 output or workload changed")
   samples.append(dict(sample=as_uint(row,"sample"),pi_only_ticks=pi,
                       rsp_only_ticks=rsp,concurrent_ticks=concurrent,
                       serial_ticks=serial,ratio_concurrent_to_serial=concurrent/serial,
                       rsp_compute_overlap_fraction=(serial-concurrent)/min(pi,rsp)))
  ratios=[s["ratio_concurrent_to_serial"] for s in samples]
  overlaps=[s["rsp_compute_overlap_fraction"] for s in samples]
  row=dict(name=name,rom_build_id=result["rom_build_id"],
       rom_sha256=result["rom_sha256"],raw_sram_sha256=result["sram_sha256"],
       archived_accepted_receipt_match=True,
       physical_PI_rate_MBps=result["physical_pi_transfer_rate_decimal_MBps"],
       production_INT4_GEMV_repeated_microkernel=True,
       synthetic_distinct_G3_groups=True,
       G3_model_weights_from_training_used=False,
       hot_KV256_and_prefetch_allocations_verified=True,
       complete_model_decoder_token_speed_measured=False,
       rspq_explicit_flush=expected_flush,
       median_concurrent_to_serial_ratio=round(statistics.median(ratios),6),
       median_overlapped_rsp_work_fraction=round(statistics.median(overlaps),6),
       samples=samples,
       physical_256kv_sampled_heap=result["physical_256kv_sampled_heap"])
  out.append(row)
  print("RAW_PHYSICAL_ACCEPT",name,"ROM",row["rom_sha256"][:14],
        "SRAM",row["raw_sram_sha256"][:14],
        "PI",row["physical_PI_rate_MBps"],
        "concurrent/serial",row["median_concurrent_to_serial_ratio"],flush=True)
 ranks={r["name"]:r for r in out}
 if not (ranks["no_flush"]["median_concurrent_to_serial_ratio"]>.998
         and .87<ranks["explicit_rspq_flush"]["median_concurrent_to_serial_ratio"]<.93
         and ranks["sampled_heap_256KV"]["physical_256kv_sampled_heap"]["observed_min_remaining_bytes"]>0):
  raise RuntimeError("unexpected physical effect and/or heap capacity")
 return dict(schema="t64-physical-G3-INT4-full-group-raw-rom-sram-reverification-v1",
   all_three_raw_rom_and_sram_sources_sha_verified=True,
   all_three_guest_status_DONE_CRC_and_build_id_verified=True,
   original_console_hardware_accessed_by_this_audit=False,
   real_RSP_INT4_and_full_G3_synthetic_group_concurrent=True,
   RSPQ_flush_important=True,
   actual_complete_decoder_generated_tokens_per_second_verified=False,
   actual_complete_decoder_heap_highwater_verified=False,
   PI_rate_14MBps_verified=False,
   records=out)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--captures-root",type=Path,required=True)
 ap.add_argument("--output",type=Path,required=True)
 args=ap.parse_args()
 if args.output.exists() or args.output.is_symlink():raise FileExistsError(args.output)
 r=reaudit(args.captures_root)
 with args.output.open("x") as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print("SAVED",args.output,flush=True)
if __name__=="__main__":main()
