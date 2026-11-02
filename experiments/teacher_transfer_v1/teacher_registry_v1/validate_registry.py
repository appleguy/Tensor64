"""Fail-closed consistency checks for owner's teacher model registry.

No model loading, no GPU reservations, no external services.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"TEACHER_MODELS.json"
DOCUMENT=ROOT/"TEACHER_MODEL_REGISTRY.md"
ACTIVE={"nemotron35_lightning","groot19","qwen36_35b_a3b","ling3_tiny"}
PARKED={
 "older_lfm2_24b","lfm25_8b","lfm25_24b","lfm25_24b_base",
 "qwen38_27b","qwen38_flash_next","qwen35_35b_base","gemma4_26b",
 "olmo_hybrid7b","granite41","dory1_4b"
}

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()

def main():
 model=json.loads(DATA.read_text(encoding="utf8"))
 doc=DOCUMENT.read_text(encoding="utf8")
 if (model.get("schema")!="tensor64-teacher-model-registry-v1" or
     model.get("canonical_issue")!="SCO-396" or
     model.get("canonical_issue_document_key")!="tensor64-teacher-model-registry" or
     model.get("as_of_date")!="2026-11-02"):
  raise ValueError("Registry identity / root issue changed")
 policy=model["hard_policy"]
 keys=("whole_model_on_single_gpu","forbid_cpu_layer_offload",
       "forbid_multi_gpu_split","require_positive_measured_runtime_headroom",
       "require_lease_and_supervisor","require_full_native_EOS_and_PAD_checks",
       "quantization_quality_check","source_roles_preserved")
 if any(policy.get(k) is not True for k in keys):
  raise ValueError("A strict teacher model or science/hardware policy was relaxed")
 if policy["vram_fixed_reserve_GiB"] is not None:
  raise ValueError("Current owner explicitly allows flexible measured reserve")
 if policy["active_status_grants_inference_permission"] is not False:
  raise ValueError("Standing GPU capacity accidentally enabled by candidate list")
 expected_runbook="experiments/teacher_transfer_v1/teacher_registry_v1/ACTIVE_TOKENIZER_ADAPTER_RUNBOOK.md"
 if model.get("current_tokenizer_adapter_runbook")!=expected_runbook:
  raise ValueError("Current ASCII tokenizer runbook pointer missing")
 research=model.get("latest_source_grouped_tokenizer_research",{})
 if (research.get("candidate_promotion_gate_pass_count")!=0 or
     research.get("native_full_head_IDs_independently_validated")!=2146304 or
     research.get("real_teacher_logits_used") is not False or
     research.get("gpu_used") is not False):
  raise ValueError("Structural/native mapping evidence must not be promoted to KD")
 aggregate_root=ROOT.parent/"precision_runtime_20261102"
 aggregate_files={
  "candidate_aggregate_sha256":aggregate_root/"active_teacher_ascii_v3/ACTIVE_TEACHER_ASCII16K_COMPARISON_V3.json",
  "native_teacher_static_full_head_adapter_sha256":aggregate_root/"active_teacher_adapters_v1/ACTIVE_SOURCE_TO_STUDENT_BRIDGE_AGGREGATES_V1.json",
 }
 for key,path in aggregate_files.items():
  if not path.is_file() or sha(path)!=research.get(key):
   raise ValueError("Executed source report checksum drift: "+key)
 runbook=ROOT/"ACTIVE_TOKENIZER_ADAPTER_RUNBOOK.md"
 if (not runbook.is_file() or
     "ASCII16K" not in runbook.read_text(encoding="utf8") or
     "full-native-head" not in runbook.read_text(encoding="utf8")):
  raise ValueError("Canonical human-readable tokenizer adapter runbook missing")
 hw=model["last_observed_hardware"]
 if hw["scope"]!="ONE_INSTANT_READ_ONLY_NOT_ADMISSION" or hw["can_be_used_for_future_admission"] is not False:
  raise ValueError("Historical hardware observation accidentally made an admission authorization")
 if hw["gpu0"]["canonical_lease_disagrees_with_physical_occupancy"] is not True:
  raise ValueError("Physical GPU0 DeepSeek occupation cannot be inferred from stale lease")
 directive=model.get("current_student_tokenizer_owner_directive",{})
 if (directive.get("frozen_ultra_only_deliverable_permitted") is not False or
     directive.get("frozen_ultra_is_only_a_historical_baseline") is not True or
     directive.get("qwen_and_groot_must_have_distinct_student_optimization_and_artifacts") is not True or
     directive.get("explicitly_no_model_training_on_private_research_only_text") is not True):
  raise ValueError("Owner-specific new-tokenizer directive was undone")
 if set(directive.get("required_independent_models",[]))!=ACTIVE:
  raise ValueError("Four independently optimized candidate students are mandatory")
 if not all(fragment in DOCUMENT.read_text(encoding="utf8") for fragment in
    ("TEACHER-SPECIFIC OPTIMIZED STUDENT TOKENIZERS ARE MANDATORY",
     "frozen Ultra tokenizer is a historical control")):
  raise ValueError("Readable registry reverted to a frozen-only default")
 if "four distinct, optimized ASCII16K" not in runbook.read_text(encoding="utf8"):
  raise ValueError("Tokenizer runbook must state owner four-student requirement")
 active=model["active"]
 retired=model["conditional_history"]
 active_ids=[m["id"] for m in active]
 historical_ids=[m["id"] for m in retired]
 if set(active_ids)!=ACTIVE or len(active_ids)!=4:
  raise ValueError("Not exactly the 4 current owner-directed teacher families")
 if set(historical_ids)!=PARKED or len(retired)!=11:
  raise ValueError("Historical model names/status set changed")
 if set(active_ids)&set(historical_ids):
  raise ValueError("Historical candidate erroneously also active")
 if any("lfm2.5" in m["source"].lower() or "qwen3.8" in m["source"].lower() for m in active):
  raise ValueError("Reasoning-only LFM2.5 or retired Qwen3.8 in active candidates")
 if any(m["thinking_off"]!="official_enable_thinking_false" for m in active):
  raise ValueError("Active model lacks official native non-thinking mode")
 for mm in active:
  if mm.get("fit")!="NOT_VERIFIED_NO_OFFLOAD":
   raise ValueError("Active model fit was promoted without native full-residency receipt")
  if mm["staged"] and (mm.get("weight_bytes") is None or mm["weight_bytes"]<=0):
   raise ValueError("Staged original weight evidence missing")
  if not mm["official_url"].startswith("https://huggingface.co/"):
   raise ValueError("Official original model link absent")
  if mm["tokenizer_alignment_legacy_percent"]<80:
   raise ValueError("Source tokenizer metric missing")
 for mm in retired:
  if mm["id"] in {"lfm25_8b","lfm25_24b"}:
   if mm["thinking_off"]!="NO_NATIVE_REASONING_OFF" or mm["status"]!="investigated_parked":
    raise ValueError("One LFM2.5 reasoning-only model accidentally preserved as active")
  if mm["id"]=="qwen38_27b" and mm["status"]!="retired":
   raise ValueError("Owner Qwen3.8 retirement was undone")
  if mm["id"]=="older_lfm2_24b" and (
      mm["status"]!="investigated_parked" or mm["thinking_off"]!="native_nonreasoning"
      or not mm["staged"]):
   raise ValueError("Older LFM2 alternative was silently promoted, lost or misclassified")
 required=(
 "SCO-396","SCO-413","SCO-414",
 "LFM2.5-8B-A1B","LFM2.5-24B-A2B","LFM2-24B-A2B",
 "Nemotron 3.5","Groot-19B-A3B","Qwen3.6-35B-A3B","Ling-3.0-tiny",
 "Qwen3.8-27B","Qwen3.8-Flash-Next",
 "No CPU","No standing","one","VRAM","Never",
 "source-group","C1","full-head"
 )
 for key in required:
  if key.lower() not in doc.lower():
   raise ValueError("Canonical human-readable registry missing: "+key)
 if not ("48b85ce9" in doc and "no future" not in doc.lower()):
  raise ValueError("Existing pending source question disappeared")
 for candidate in active:
  if candidate["name"] not in doc:
   raise ValueError("Machine active model not reflected in authored registry")
 for candidate in retired:
  aliases=(candidate["name"],candidate["source"].split("/")[-1])
  if (not any(a in doc for a in aliases) and candidate["id"] not in (
      "qwen35_35b_base","gemma4_26b","granite41","dory1_4b")):
   raise ValueError("Archived model missing from written history: "+candidate["id"])
 print("TEACHER_REGISTRY_VALIDATED",json.dumps({
   "active":active_ids,"historical":len(retired),
   "qwen38_retired":True,"lfm25_reasoning_only_both_parked":True,
   "single_GPU_only":True,"offloading_forbidden":True,
   "flexible_measured_headroom":True,
   "model_admission_granted":False,
   "json_sha256":sha(DATA),"document_sha256":sha(DOCUMENT)
 },sort_keys=True))
if __name__=="__main__":
 main()
