"""Fail-closed consistency checks for owner's teacher model registry.

No model loading, no GPU reservations, no external services.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"TEACHER_MODELS.json"
DOCUMENT=ROOT/"TEACHER_MODEL_REGISTRY.md"
COMPLETED={"nemotron35_lightning","groot19","qwen36_35b_a3b","ling3_tiny"}
OLD_ACTIVE=COMPLETED-{"groot19"}
ADDED={"mellum2_12b_a25b_instruct","gemma4_26b","xing4_29b_a4b"}
ACTIVE=OLD_ACTIVE|ADDED
PARKED={
 "groot19", "older_lfm2_24b","lfm25_8b","lfm25_24b","lfm25_24b_base",
 "qwen38_27b","qwen38_flash_next","qwen35_35b_base",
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
 if set(directive.get("required_independent_models",[]))!=COMPLETED:
  raise ValueError("Original four distinct verified student research artifacts must be preserved")
 override=model.get("active_analysis_override",{})
 if (set(override.get("active_teacher_ids",[]))!=ACTIVE or
     set(override.get("parked_teacher_ids",[]))!={"groot19"} or
     override.get("preserve_completed_four_student_research_artifacts") is not True or
     override.get("groot_new_inference_or_reoptimization_authorized") is not False):
  raise ValueError("Current owner SIX-active / one parked teacher pivot not enforced")
 if not all(fragment.lower() in doc.lower() for fragment in
    ("TEACHER-SPECIFIC OPTIMIZED STUDENT TOKENIZERS ARE MANDATORY",
     "SIX ACTIVE TEACHER CANDIDATES",
     "frozen Ultra is only a historical comparator",
     "Groot-19B is investigated/parked")):
  raise ValueError("Readable registry reverted to an obsolete teacher roster or frozen-only target")
 if not all(x in runbook.read_text(encoding="utf8") for x in ("FOUR completed new 16K student tokenizers", "CURRENT ACTIVE TEACHERS: SIX", "GROOT IS INVESTIGATED/PARKED")):
  raise ValueError("Runbook must distinguish six current active teachers from four completed original students")
 # A later agent must never replace four individually optimized students with
 # the historical frozen Ultra, or mislabel static source IDs as real softmax.
 portfolio=model.get("current_selected_student_portfolio",{})
 selected_path=ROOT.parent/"precision_runtime_20261102/selected_per_teacher_students_v1"
 required_files={
   "selected_portfolio_aggregate_sha256":"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json",
   "individual_source_output_head_adapter_aggregate_sha256":"FOUR_SELECTED_MODEL_NATIVE_ADAPTER_AGGREGATE_V1.json",
   "optional_input_embedding_blueprint_aggregate_sha256":"FOUR_STUDENT_EMBED_INIT_AGGREGATE_V1.json",
 }
 if (portfolio.get("status")!="FOUR_DISTINCT_UNTRAINED_RESEARCH_STUDENTS_SELECTED_AND_VERIFIED" or
     portfolio.get("four_selected_student_tokenizers_distinct") is not True or
     portfolio.get("old_ultra_selected") is not False or
     portfolio.get("student_model_training_authorized") is not False or
     portfolio.get("gpu_used") is not False or
     portfolio.get("teacher_model_full_logits_currently_scored_for_new_candidates") is not False or
     portfolio.get("native_teacher_output_classes_independently_verified")!=784896 or
     portfolio.get("diagnostics_previous_exposure")!="EXPLORATORY_REUSED_NOT_FRESH_LOCKBOX"):
  raise ValueError("New per-teacher optimized student evidence or source-role policy changed")
 for key,relative in required_files.items():
  location=selected_path/relative
  if not location.is_file() or sha(location)!=portfolio.get(key):
   raise ValueError("Selected per-teacher student native aggregate SHA drift: "+key)
 chosen=portfolio.get("models",{})
 if set(chosen)!=COMPLETED or len({v.get("tokenizer_sha256") for v in chosen.values()})!=4:
  raise ValueError("Four genuine optimized individual candidate tokenizer hashes required")
 historical_sha="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
 if any(v.get("tokenizer_sha256")==historical_sha or v.get("new_student_ordinary_zero_firsthop") is None
        or v.get("native_source_output_width") not in (131072,248320,157184)
        for v in chosen.values()):
  raise ValueError("Frozen historical control selected or one model source head missing")
 if sum(v["native_source_output_width"] for v in chosen.values())!=784896:
  raise ValueError("Four original output heads not fully accounted")
 data=json.loads((selected_path/"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json").read_text(encoding="utf8"))
 adapter=json.loads((selected_path/"FOUR_SELECTED_MODEL_NATIVE_ADAPTER_AGGREGATE_V1.json").read_text(encoding="utf8"))
 initializer=json.loads((selected_path/"FOUR_STUDENT_EMBED_INIT_AGGREGATE_V1.json").read_text(encoding="utf8"))
 for key,v in chosen.items():
  name=v["candidate_id"]
  if (data["selected"][name]["source_candidate_sha256"]!=v["tokenizer_sha256"] or
      adapter["model_maps"][name]["selected_student_SHA256"]!=v["tokenizer_sha256"] or
      initializer["models"][name]["student_sha256"]!=v["tokenizer_sha256"] or
      adapter["model_maps"][name]["ordinary_student_IDs_with_no_firsthop"]!=
          v["new_student_ordinary_zero_firsthop"]):
   raise ValueError("Model-specific selected student, native map and donor recipe disagree")
 if ("FOUR completed new 16K student tokenizers" not in runbook.read_text(encoding="utf8")
       or "CURRENT DELIVERABLE IS COMPLETE AT THE TOKENIZER" not in doc
       or not (selected_path/"RESULTS.md").is_file()):
  raise ValueError("Current next-agent entrypoint was lost")
 # New owner-selected research candidates: exactly one unique new untrained
 # ASCII16K student per newly active model; previous four are immutable.
 expanded=model.get("expanded_teacher_student_portfolio_v1",{})
 relative="experiments/teacher_transfer_v1/precision_runtime_20261102/expanded_teachers_v1/RESULTS.json"
 new_file=ROOT.parent/relative.removeprefix("experiments/teacher_transfer_v1/")
 if expanded.get("source")!=relative or not new_file.is_file() or \
    sha(new_file)!=expanded.get("source_sha256"):
  raise ValueError("New three-teacher optimizer aggregate missing or changed")
 new_json=json.loads(new_file.read_text(encoding="utf8"))
 if set(expanded.get("models",{}))!=ADDED or \
    expanded.get("new_student_language_model_heads_trained") is not False or \
    expanded.get("new_native_full_head_adapters_built") is not True or \
    expanded.get("native_head_adapter_scope")!="STRUCTURAL_STATIC_FIRSTHOP_ALL_NATIVE_IDS_NOT_CONDITIONAL_POSTERIOR" or \
    expanded.get("static_native_head_classes_independently_mapped")!=491520 or \
    expanded.get("source_special_eos_pad_real_logit_semantics_qualified") is not False or \
    expanded.get("xing_original_document_start_context_correction_needed") is not True or \
    expanded.get("wrx_gpu2_synthetic_cuda_proof")!="BLOCKED_UNREVIEWED_NVIDIA_DRIVER_EVENTS_NO_GPU_LAUNCHED" or \
    expanded.get("wrx_native_cpu_full_head_mass_cases_passed")!=9 or \
    expanded.get("teacher_logits_scored") is not False or \
    expanded.get("gpu_inference_admitted") is not False or \
    expanded.get("diagnostics_reused_exploratory") is not True or \
    set(directive.get("current_active_six_model_ids",[]))!=ACTIVE or \
    set(portfolio.get("current_active_analysis_models",[]))!=ACTIVE:
  raise ValueError("Active six teacher research, structural adapter and source policy drift")
 lab=ROOT.parent/"tokenizer_lab_v1"
 for key,relative,digest in (
    ("static_native_map_aggregate","GEOMETRY_AGGREGATE.json",
     "static_native_map_aggregate_sha256"),
    ("independent_full_id_audit","INDEPENDENT_AUDIT.json",
     "independent_full_id_audit_sha256")):
  if (expanded.get(key)!="experiments/teacher_transfer_v1/tokenizer_lab_v1/"+relative or
       not (lab/relative).is_file() or sha(lab/relative)!=expanded.get(digest)):
   raise ValueError("Independently verified new native source full-ID map changed: "+key)
 lab_geom=json.loads((lab/"GEOMETRY_AGGREGATE.json").read_text(encoding="utf8"))
 lab_audit=json.loads((lab/"INDEPENDENT_AUDIT.json").read_text(encoding="utf8"))
 if (set(lab_geom.get("models",{}))!={"Mellum2","Gemma4","Xing4"} or
     set(lab_audit.get("models",{}))!=set(lab_geom["models"]) or
     sum(m["native_head_width"] for m in lab_geom["models"].values())!=491520 or
     lab_geom.get("real_teacher_logits_used") is not False or
     lab_audit.get("real_teacher_logits_used") is not False):
  raise ValueError("New native source head bridge is incomplete or misrepresented")
 map_new={"mellum2_12b_a25b_instruct":"Mellum2",
          "gemma4_26b":"Gemma4","xing4_29b_a4b":"Xing4"}
 if set(new_json.get("selected_three_student_SHA256",{}))!=set(map_new.values()) or \
    not new_json.get("research_only_not_model_training_authorized") or \
    new_json.get("real_teacher_logits_used") is not False or \
    new_json.get("student_new_embeddings_heads_trained") is not False:
  raise ValueError("New teacher/student research gate or artifact count drift")
 priv=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/selected_optimized_ascii16k_v1_run01")
 for model_id,short in map_new.items():
  candidate=expanded["models"][model_id]
  digest=new_json["selected_three_student_SHA256"][short]
  path=priv/(short+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if candidate.get("student_tokenizer_sha256")!=digest or \
     candidate.get("native_tokenizer_sha256")!=new_json["model_results"][short]["source_native_tokenizer_sha256"] or \
     not path.is_file() or sha(path)!=digest:
   raise ValueError("New teacher specific private optimized student pin drift")
 if len(set(new_json["selected_three_student_SHA256"].values())|
        {item["tokenizer_sha256"] for item in chosen.values()})!=7:
  raise ValueError("All six active + parked research tokenizer vocabularies must be distinct")
 # Do not let a promising structural challenger silently replace the
 # original selected Mellum student or be promoted as trained model quality.
 alternatives=expanded.get("alternative_tokenizer_studies",{})
 if (set(alternatives)!={"mellum_native_merge_frequency_closure","mellum_maxlen16","mellum_native_frequency_max16","mellum_native_max16_fast_pretokenizer"} or
     expanded.get("alternative_research_requires_fresh_student_CE_KD_and_N64_acceptance") is not True or
     expanded.get("selected_mellum_student_sha256_unchanged_after_challenger")!=
       expanded["models"]["mellum2_12b_a25b_instruct"]["student_tokenizer_sha256"]):
  raise ValueError("Missing preserved Mellum source/length tokenizer alternatives")
 for label,record in alternatives.items():
  if (record.get("research_only_not_default") is not True or
      record.get("original_selected_student_retained") is not True or
      record.get("trained_student_quality_gate_pass") is not False or
      record.get("real_source_native_logits_scored") is not False):
   raise ValueError("Mellum structural challenger was falsely promoted as trained")
  for key in ("result_path","firsthop_path","previously_viewed_diagnostics_path","preregistered_plan_path"):
   relative=record.get(key)
   if relative is None:continue
   if not relative.startswith("experiments/teacher_transfer_v1/tokenizer_lab_v1/"):
    raise ValueError("Mellum evidence pointer escaped scope")
   local=ROOT.parent/(relative.removeprefix("experiments/teacher_transfer_v1/"))
   if not local.is_file() or sha(local)!=record.get(key.replace("_path","_sha256")):
    raise ValueError("Mellum challenger evidence SHA mismatch: "+key)
 winner=alternatives["mellum_native_merge_frequency_closure"]
 merge_receipt=json.loads((lab/"MELLUM_MERGE_CHALLENGER_AGGREGATE.json").read_text(encoding="utf8"))
 geometry_receipt=json.loads((lab/"MELLUM_MERGE_CHALLENGER_FIRSTHOP.json").read_text(encoding="utf8"))
 if (merge_receipt.get("chosen_profile")!="frequency_closure" or
     merge_receipt.get("chosen_candidate_tokenizer_SHA256")!=winner.get("candidate_student_tokenizer_sha256") or
     merge_receipt.get("fresh_lockbox_confirmation") is not False or
     geometry_receipt["result"]["baseline"]["student_no_onehop_ids"]!=537 or
     geometry_receipt["result"]["candidate"]["student_no_onehop_ids"]!=0 or
     geometry_receipt.get("conditional_teacher_likelihood_exact") is not False):
  raise ValueError("Native teacher-merge challenger is incomplete or overstated")
 cap=alternatives["mellum_native_frequency_max16"]
 fast=alternatives["mellum_native_max16_fast_pretokenizer"]
 cap_src=json.loads((lab/"MELLUM_NATIVE_MAX16_RESEARCH.json").read_text(encoding="utf8"))
 fast_src=json.loads((lab/"MELLUM_FAST_PRETOKENIZER_AGGREGATE.json").read_text(encoding="utf8"))
 if (cap.get("candidate_student_tokenizer_sha256")!=cap_src.get("candidate_student_sha256") or
     cap_src.get("preregistered_research_gate_pass") is not True or
     cap_src.get("candidate_structural",{}).get("max_raw_token_length")>16 or
     cap_src.get("firsthop_original_native_full_head",{}).get("ordinary_student_ids_without_firsthop")!=0 or
     cap_src.get("student_embeddings_output_heads_trained") is not False or
     fast.get("candidate_student_tokenizer_sha256")!=fast_src.get("fast_pretokenizer_student_sha256") or
     fast_src.get("predeclared_all_gates_passed") is not True or
     fast_src.get("student_vocab_ID_byte_mapping_unchanged") is not True or
     fast_src.get("GPU_used") is not False):
  raise ValueError("Native Mellum max16 / fast-pretokenizer research receipt not accepted")
 rom=expanded.get("N64_BE_decoder_only_research",{})
 if (rom.get("nine_model_count")!=9 or
     rom.get("rom_linked_or_physical_measured") is not False or
     rom.get("encoder_included") is not False or
     rom.get("student_weights_trained") is not False or
     expanded.get("source_clean_student_training_authorized") is not False):
  raise ValueError("ROM decoder source-only / student-weight research gate changed")
 for rel,expected in (
    ("N64_BE_DECODER_ROM_AGGREGATE.json",rom.get("summary_sha256")),
    ("N64_BE_DECODER_ROM_INDEPENDENT.json",rom.get("independent_verification_sha256")),
    ("WRX_MELLUM_ENCODER_HOST_PROFILE.json",rom.get("host_profile_sha256"))):
  pointer_key=({"N64_BE_DECODER_ROM_AGGREGATE.json":"summary_path",
                "N64_BE_DECODER_ROM_INDEPENDENT.json":"independent_verification_path",
                "WRX_MELLUM_ENCODER_HOST_PROFILE.json":"host_profile_path"})[rel]
  if (rom.get(pointer_key)!="experiments/teacher_transfer_v1/tokenizer_lab_v1/"+rel or
      not (lab/rel).is_file() or sha(lab/rel)!=expected):
   raise ValueError("Source-only big-endian ROM decoder evidence pin drift")
 rom_full=json.loads((lab/"N64_BE_DECODER_ROM_AGGREGATE.json").read_text(encoding="utf8"))
 rom_audit=json.loads((lab/"N64_BE_DECODER_ROM_INDEPENDENT.json").read_text(encoding="utf8"))
 if (set(rom_full.get("models",{}))!={"Nemotron","Qwen36","Ling","Mellum_V2","Gemma4","Xing4","Mellum_piece_max16","Mellum_native","Mellum_native_max16"} or
     rom_audit.get("binary_ordinal_byte_vectors_verified")!=9 or
     rom_full.get("ROM_linked_to_N64_binary") is not False or
     rom_audit.get("N64_physical_executed") is not False):
  raise ValueError("Nine big-endian decoder studies were overstated or incomplete")
 # New current-owner runtime policy: the physical N64 is student-native
 # only. UTF-8 design is English-prioritized, and max16 is experimental.
 policy=model.get("owner_student_runtime_tokenizer_policy_20261102",{})
 if (policy.get("student_vocab_size")!=16384 or
     policy.get("runtime_output_id_space")!="native_student_16K_only" or
     policy.get("N64_runtime_teacher_tokenizer_required") is not False or
     policy.get("N64_runtime_teacher_vocabulary_bytes")!=0 or
     policy.get("N64_runtime_teacher_to_student_map_bytes")!=0 or
     policy.get("N64_runtime_translation_weights_bytes")!=0 or
     policy.get("N64_runtime_token_projection_operations")!=0 or
     policy.get("N64_runtime_host_proxy_token_translation") is not False or
     policy.get("off_device_teacher_prob_mapping_allowed") is not True or
     policy.get("hard_ASCII_only_learned_merge_rule_for_future") is not False or
     policy.get("hard_max_token_bytes_16_for_future") is not False or
     policy.get("historical_six_selected_ascii_merged_student_artifacts_immutable") is not True or
     policy.get("teacher_boundary_refined_oracle_only_off_console") is not True or
     policy.get("source_native_merge_subset_is_compression_monotone_proof") is not False or
     policy.get("future_real_N64_bundle_verified") is not False):
  raise ValueError("Owner UTF-8/student-only native N64 tokenizer rule was lost")
 curriculum=policy.get("research_only_curriculum",{})
 lab=ROOT.parent/"tokenizer_lab_v1"
 for path_key,sha_key,filename in (
      ("file","sha256","TENSOR64_UTF8_CURRICULUM_V1.jsonl"),
      ("comparison_file","comparison_sha256","TENSOR64_UTF8_CURRICULUM_COMPARISON_V1.json")):
  expected_path="experiments/teacher_transfer_v1/tokenizer_lab_v1/"+filename
  if (curriculum.get(path_key)!=expected_path or not (lab/filename).is_file() or
      sha(lab/filename)!=curriculum.get(sha_key)):
   raise ValueError("New UTF-8 source-role curriculum input/output SHA mismatch")
 curr_manifest=json.loads((lab/"TENSOR64_UTF8_CURRICULUM_MANIFEST_V1.json").read_text(encoding="utf8"))
 curr_result=json.loads((lab/"TENSOR64_UTF8_CURRICULUM_COMPARISON_V1.json").read_text(encoding="utf8"))
 if (curriculum.get("count")!=96 or curriculum.get("topic_families")!=12 or
     curriculum.get("nonascii_rows")!=21 or
     curriculum.get("student_head_weight_training_authorized") is not False or
     curriculum.get("independent_teacher_quality_lockbox") is not False or
     curr_manifest.get("training_admission") is not False or
     curr_manifest.get("independent_quality_lockbox") is not False or
     curr_manifest.get("file_sha256")!=curriculum.get("sha256") or
     curr_result.get("curriculum_rows")!=96 or
     curr_result.get("utf8_non_ascii_rows")!=21 or
     len(curr_result.get("per_student",{}))!=10 or
     curr_result.get("source_clean_independent_quality_lockbox") is not False or
     curr_result.get("student_model_weights_trained") is not False):
  raise ValueError("UTF8 diagnostic was falsely promoted to student training/quality evidence")
 if (policy.get("contract_file")!="experiments/teacher_transfer_v1/tokenizer_lab_v1/ON_DEVICE_TOKENIZER_ABI.md" or
     not (lab/"ON_DEVICE_TOKENIZER_ABI.md").is_file() or
     not all(k in (lab/"ON_DEVICE_TOKENIZER_ABI.md").read_text(encoding="utf8").lower()
       for k in ("no additional n64 runtime model weights","teacher id","utf-8","16-byte maximum"))):
  raise ValueError("Native N64 student-only no-tokenizer-translation ABI not documented")
 if not all(k in doc.lower() for k in ("one native student tokenizer","english-prioritized utf-8")):
  raise ValueError("Readable registry lacks superseding no-runtime-bridge and Unicode policy")
 if not all(k in runbook.read_text(encoding="utf8").lower()
            for k in ("n64 runs only the student tokenizer","max-token cap is optional")):
  raise ValueError("Runtime tokenizer runbook lacks owner hard no-translation rule")
 active=model["active"]
 retired=model["conditional_history"]
 active_ids=[m["id"] for m in active]
 historical_ids=[m["id"] for m in retired]
 if set(active_ids)!=ACTIVE or len(active_ids)!=6:
  raise ValueError("Not exactly the 6 current owner-directed active teacher families")
 if set(historical_ids)!=PARKED or len(retired)!=11:
  raise ValueError("Historical model names/status set changed")
 if set(active_ids)&set(historical_ids):
  raise ValueError("Historical candidate erroneously also active")
 if any("lfm2.5" in m["source"].lower() or "qwen3.8" in m["source"].lower() for m in active):
  raise ValueError("Reasoning-only LFM2.5 or retired Qwen3.8 in active candidates")
 if any(m["thinking_off"]!="official_enable_thinking_false" for m in active if m["id"] in OLD_ACTIVE):
  raise ValueError("Established active model lost accepted native no-thinking status")
 if any(m["thinking_off"] not in (
      "native_instruct_no_thinking_template_to_verify",
      "source_no_thinking_prompt_requires_runtime_validation","NOT_VERIFIED")
       for m in active if m["id"] in ADDED):
  raise ValueError("New candidate reasoning-off status not separately qualified")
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
  if mm["id"]=="groot19" and (mm.get("status")!="investigated_parked" or "owner" not in mm.get("reason","").lower()):
   raise ValueError("Groot was not reliably parked by owner directive")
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
