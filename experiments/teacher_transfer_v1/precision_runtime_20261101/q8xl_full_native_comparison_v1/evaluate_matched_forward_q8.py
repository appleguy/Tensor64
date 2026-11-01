"""Source-verified one-pair GPU1 Q8_0 versus Q8_K_XL forward-time comparison."""
from pathlib import Path
import hashlib,json,re
Q8=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_matched_v11_20261101_06")
QXL=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05")
ORIG=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_run_20261101_04")
SPEC_Q8=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q8_MATCHED_GPU1_V11_SPEC_20261101.json")
SPEC_QXL=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_UNSLOTH_Q8XL_GPU1_V11_SPEC_20261101.json")
OUT=Q8/"MATCHED_NATIVE_GPU1_Q8_Q8XL_FORWARD_20261101.json"
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()
def collect(root,specfile):
 s=json.loads(specfile.read_text())
 j=json.loads((root/"SEQUENCE_EXIT.json").read_text())
 if len(s["jobs"])!=1 or j["jobs"][0]["exitCode"]!=0 or not j.get("leaseReleased") or j.get("leaseReleaseError"):
  raise ValueError("not a successful admission-protected run")
 logs=list(root.glob("*.stdout.log"))
 if len(logs)!=1:raise ValueError("missing or multiple source stdout")
 log=logs[0].read_text()
 m=re.search(r"mode=reference rows=(\d+) vocab=(\d+) tokens_fed=(\d+) forward_seconds=([\d.]+) forward_tok_s=([\d.]+)",log)
 if not m:raise ValueError("native scorer forward evidence missing")
 rows,vocab,tokens,seconds,tps=m.groups()
 if (int(rows),int(vocab),int(tokens))!=(660,128000,1370):
  raise ValueError("native score workload shifted")
 return s,j,{"contexts":26,"rows":int(rows),"vocab":int(vocab),"tokens_fed":int(tokens),
             "forward_seconds":float(seconds),"forward_tokens_per_s":float(tps),
             "peak_VRAM_MiB":j["jobs"][0]["vram"]["peakMiB"],
             "sequence_exit_SHA256":sha(root/"SEQUENCE_EXIT.json")}
def main():
 if OUT.exists():raise FileExistsError("no reusing original matched-control receipt")
 a,ja,x=collect(Q8,SPEC_Q8);b,jb,y=collect(QXL,SPEC_QXL)
 for s in (a,b):
  if s["gpu_index"]!=1 or s["gpu_uuid"]!="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9":
   raise ValueError("matched GPU1 hardware changed")
  if s["jobs"][0]["argv"][6:9]!=["2","99","none"]:raise ValueError("workload thread or GPU layers drift")
  if s["jobs"][0]["argv"][3]!="reference":raise ValueError("not full native logprob scoring")
 if a["jobs"][0]["argv"][0]!=b["jobs"][0]["argv"][0] or a["jobs"][0]["argv"][2]!=b["jobs"][0]["argv"][2]:
  raise ValueError("native scorer binary or request source differ")
 if a["jobs"][0]["env"]!=b["jobs"][0]["env"]:raise ValueError("native runtime environment differs")
 if a["event_record_exclusions"]!=b["event_record_exclusions"]:
  raise ValueError("hardware event safety rules differ")
 if a["custom_metadata"]["policy_sha256"]!=b["custom_metadata"]["current_policy_sha256_at_spec_creation"]:
  raise ValueError("policy checksum differs")
 old=ORIG/"T64LP001_LFM_POST_Q4_C1_FULL_660_F32LE.bin"
 current=Q8/"T64LP001_LFM_POST_Q8_MATCHED_C1_660_F32LE.bin"
 digest=sha(old)
 if digest!=sha(current) or digest!="97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562":
  raise ValueError("Q8_0 old/new full 660x128K log probabilities are NOT byte identical")
 if (x["peak_VRAM_MiB"],y["peak_VRAM_MiB"])!=(9099,9413):
  raise ValueError("native Q8 vRAM peak changed")
 metric={
 "schema":"t64-sco301-gpu1-Q8_0-versus-Unsloth-Q8XL-one-pair-forward-speed-v1",
 "scope":"C1 source-only; forward-phase-only; n=1 each, non-interleaved, NOT end-to-end or settled performance ranking",
 "same_physical_GPU1_UUID":a["gpu_uuid"],
 "same_compiled_scorer_sha256":sha(Path(a["jobs"][0]["argv"][0])),
 "same_C1_requests_sha256":"ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9",
 "same_policy_sha256":a["custom_metadata"]["policy_sha256"],
 "same_native_runtime_env":True,
 "same_v11_admission_event_rules":True,
 "fresh_original_Q8_0_reference_replay_byte_identical":True,
 "full_native_Q8_0_reference_SHA256":digest,
 "Q8_0":x, "Unsloth_Q8_K_XL":y,
 "Q8_K_XL_forward_throughput_fraction_of_Q8_0":y["forward_tokens_per_s"]/x["forward_tokens_per_s"],
 "Q8_K_XL_forward_time_fraction_over_Q8_0":y["forward_seconds"]/x["forward_seconds"],
 "no_paid_inference":True,"no_BF16_or_FP8_inference":True,
 "model_quantized_below_Q8":False,"model_was_not_restarted_Maya":True,
 "production_strategy":"measure with ABBA paired trials and student CE/KD before selecting bulk teacher",
 }
 OUT.write_text(json.dumps(metric,sort_keys=True,indent=2)+"\n",encoding="utf8")
 if json.loads(OUT.read_text())!=metric:raise IOError("aggregate readback changed")
 print("Q8_Q8XL_MATCHED_FORWARD_RESULT",json.dumps({
  "q8_tps":x["forward_tokens_per_s"],"q8xl_tps":y["forward_tokens_per_s"],
  "q8xl_tps_loss_percent":100*(1-metric["Q8_K_XL_forward_throughput_fraction_of_Q8_0"]),
  "q8xl_forward_time_increase_percent":100*(metric["Q8_K_XL_forward_time_fraction_over_Q8_0"]-1),
  "exact_q8_replay":True,"receipt_sha256":sha(OUT)}))
if __name__=="__main__":main()
