#!/usr/bin/env python3
"""Read-only source-and-physical-evidence go/no-go for N64 grouped decoder.

The old Q1 decoder is a real generative 10-layer implementation with only an
80-token context. The G3 test uses synthetic weight groups and a real RSP
INT4 kernel, but does not generate full-model tokens. Do not conflate them.
"""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
FILES={
 "legacy_q1_decoder":"benchmarks/n64/t64_q1_decoder.c",
 "g3_probe":"benchmarks/n64/grouped_stream_probe.c",
 "n64_main":"benchmarks/n64/bench.c",
 "strict_verifier":"scripts/verify_grouped_stream_physical.py",
}
def sha(p):
 # Compare immutable source *content* across native Windows Git CRLF
 # checkouts and Mac LF checkouts. No ROM or SRAM data uses this path.
 data=p.read_bytes()
 if b"\r" in data.replace(b"\r\n",b""):
  raise RuntimeError("Unexpected lone CR in source file")
 return hashlib.sha256(data.replace(b"\r\n",b"\n")).hexdigest()
def has_macro(s,name,value):
 return re.search(r"^#define\s+"+re.escape(name)+r"\s+"+re.escape(value),s,re.M) is not None
def audit():
 sources={k:(ROOT/p).read_text() for k,p in FILES.items()}
 legacy=sources["legacy_q1_decoder"];g3=sources["g3_probe"]
 checks={
 "legacy_decoder_genuine_generative_loop":"q1_forward_step(e, last_token" in legacy,
 "legacy_ten_physical_layers":has_macro(legacy,"Q1_LAYERS","10u"),
 "legacy_context_limited_to_80":has_macro(legacy,"Q1_MAX_CTX","80u"),
 "legacy_generation_cap_64":has_macro(legacy,"Q1_MAX_GEN_TOKENS","64u"),
 "legacy_pack_magic":'#define Q1_MAGIC "T64Q1PAK"' in legacy,
 "g3_uses_production_rsp_int4":'gemv_i4v_' in g3,
 "g3_explicitly_no_full_attention_decoder":'full_decoder_with_attention_verified=0' in g3,
 "g3_does_not_call_q1_decoder":'q1_forward_step(' not in g3,
 "n64_bench_has_separate_grouped_mode":"MODEL_GROUPED_STREAM_PROBE" in sources["n64_main"],
 "strict_verifier_fails_to_claim_native_tokens":'"native_generated_tokens_per_second_verified":False' in sources["strict_verifier"],
 }
 if not all(checks.values()):
  raise RuntimeError("Native source evidence changed, review required: "+str(checks))
 heap=json.loads((ROOT/"docs/research_notes/2026-10-12_physical_g3_int4_heap_highwater_v1.json").read_text())
 physical=json.loads((ROOT/"docs/research_notes/2026-10-13_physical_G3_INT4_ROM_SRAM_flush_reaudit_v1.json").read_text())
 assert physical["all_three_raw_rom_and_sram_sources_sha_verified"]
 free=heap["physical_256kv_sampled_heap"]["observed_min_remaining_bytes"]
 if free!=326088 or heap["physical_256kv_sampled_heap"]["actual_complete_decoder_peak_verified"]:
  raise RuntimeError("Native physical high-water evidence changed")
 return dict(schema="t64-full-grouped-decoder-native-N64-admission-gate-v1",
  source_sha256={k:sha(ROOT/p) for k,p in FILES.items()},
  all_source_facts_verified=checks,
  existing_production_rsp_INT4_full_group_PI_overlap_physically_verified=True,
  native_full_grouped_decoder_toks_per_sec_measured=False,
  native_full_grouped_decoder_complete_rdram_highwater_measured=False,
  legacy_generative_decoder="Q1: 10 layers, 80-token context; not current grouped Ultra",
  grouped_stream_probe="G3: synthetic groups + independent production RSP INT4, not full model decoding",
  measured_synthetic_heap_min_remaining_bytes=free,
  status="NOT_ADMITTED_FOR_NATIVE_GROUPED_TOKEN_RATE_CLAIMS",
  physical_console_accessed=False,training_performed=False,
  missing_requirements=[
   "Versioned source/checkpoint SHA-verified real G3 grouped INT4 weight/export pack",
   "Integrated G3 2x2x3 forward with attention, SwiGLU, 256 hot KV and tied 8k output head",
   "Explicit rspq_flush PI/RSP prefetch overlap under per-token timing windows",
   "Combined live 8MiB stack/activation/KV/group/prefetch high-water, no inferred memory fit",
   "Strict physical ROM-SRAM DONE/CRC and actual generated token IDs/ticks/tokens-per-second",
   "For MoE: loaded trained routers/experts, per-expert fetch/cache telemetry with no simulated hits"
  ])
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
 r=audit()
 with a.out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print("N64_GROUPED_DECODER_GATE",r["status"],"HEAP_REMAINING",r["measured_synthetic_heap_min_remaining_bytes"])
if __name__=="__main__":main()
