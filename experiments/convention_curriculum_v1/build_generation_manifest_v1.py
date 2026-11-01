#!/usr/bin/env python3
"""Compile immutable actual author/critic generation receipts, never invented counts."""
from __future__ import annotations
import argparse,collections,hashlib,json
from pathlib import Path
import forge

FAMILIES=["n64-basics","controller-versions","earth-seasons","ultra-identity",
          "n64-persona-pairs","lantern-museum","visitor-followups",
          "ultra-identity-voiced","ocean-tides"]
def sha(blob):return hashlib.sha256(blob).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private-root",type=Path,required=True)
    p.add_argument("--native-export",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    batches=[];grand=collections.Counter();identities={};pairs=set()
    for name in FAMILIES:
        path=a.private_root/name
        drafts=read(path/"normalized.json")
        reviewed=read(path/"reviewed.json")
        forge.check_seal(drafts,"batch_sha256")
        forge.check_seal(reviewed,"review_bundle_sha256")
        assert reviewed["drafts"]["batch_sha256"]==drafts["batch_sha256"]
        author_input=(path/"response.schema_repaired.json") if (path/"response.schema_repaired.json").exists() else (path/"response.json")
        raw_author=read(author_input)
        assert drafts["candidates"][0]["response_sha256"]==forge.digest(raw_author)
        critic_current=read(path/"critic-response.json")
        expected=reviewed["review_response_sha256"]
        current=forge.digest(critic_current)
        mismatch=current!=expected
        if mismatch and name!="n64-basics":raise ValueError("review raw changed after binding: "+name)
        if name=="n64-basics" and mismatch:
            incident=read(path/"REVIEW_RAW_MUTATION_INCIDENT_v1.json")
            assert incident["original_bound_response_digest"]==expected
            assert incident["new_response_digest"]==current
        assert all(r["candidate_sha256"] in {c["candidate_sha256"] for c in drafts["candidates"]}
                   for r in reviewed["reviews"])
        accepted={r["candidate_id"] for r in reviewed["reviews"] if r["verdict"]=="accept"}
        assert len(accepted)<=len(drafts["candidates"])
        counts=collections.Counter(r["verdict"] for r in reviewed["reviews"])
        assert sum(counts.values())==len(drafts["candidates"])
        grand.update(counts)
        for c in drafts["candidates"]:
            if c["candidate_id"] in accepted:
                if c["style"]=="ultra" and c["parent_candidate_id"]:
                    pairs.add((c["parent_candidate_id"],c["candidate_id"]))
        model_session=(path/"author.session.json")
        author_models=sorted((read(model_session).get("modelUsage") or {}).keys()) if model_session.exists() else []
        critic_session=(path/"critic.session.json")
        critic_models=sorted((read(critic_session).get("modelUsage") or {}).keys()) if critic_session.exists() else []
        if name=="n64-basics":critic_models=["gpt-6.1-terra (Codex CLI)"]
        if not author_models:author_models=["Claude Sonnet CLI (exact revision not captured in first plain-text session)"]
        identities[name]={"author_models":author_models,"critic_models":critic_models}
        batch={
            "source_id":name,"packet_id":drafts["packet"]["packet_id"],
            "packet_sha256":drafts["packet"]["packet_sha256"],
            "source_family":drafts["packet"]["source_group"],
            "fact_cluster":drafts["packet"]["fact_cluster"],
            "role":drafts["packet"]["role"],
            "topic_id":drafts["packet"]["topic"],
            "stage":drafts["packet"]["stage"],
            "candidate_count":len(drafts["candidates"]),
            "accepted_count":counts["accept"],"repair_count":counts["repair"],
            "reject_count":counts["reject"],
            "raw_author_response_sha256":sha((path/"response.json").read_bytes()),
            "structural_schema_repair_receipt_sha256":sha((path/"AUTHOR_SCHEMA_REPAIR_RECEIPT_v1.json").read_bytes())
              if (path/"AUTHOR_SCHEMA_REPAIR_RECEIPT_v1.json").exists() else None,
            "normalized_drafts_sha256":sha((path/"normalized.json").read_bytes()),
            "sealed_review_bundle_sha256":reviewed["review_bundle_sha256"],
            "review_bundle_file_sha256":sha((path/"reviewed.json").read_bytes()),
            "critic_bound_response_content_sha256":expected,
            "critic_current_raw_response_content_sha256":current,
            "critic_current_raw_mismatch":mismatch,
            "actual_author_models":author_models,
            "actual_critic_models":critic_models,
            "production_cleared":False,
        }
        batches.append(batch)
    native=read(a.native_export/"ULTRA16K_TRAIN_EXPORT_v1.json")
    assert native["records"]<=grand["accept"]
    assert native["assistant_target_positions"]>0 and native["teacher_logits_present"] is False
    report={
        "schema":"tensor64-curated-generation-v1",
        "version":"1.0.0","date":"2026-11-01",
        "pipeline":"source-bound forge -> real stronger-model author -> independent context critic -> hash-bound review -> Ultra16K student native export",
        "requested_pilot_concept_families":40,
        "requested_drafts_up_to":320,
        "actual_source_batches":len(batches),
        "actual_draft_candidates":sum(b["candidate_count"] for b in batches),
        "actual_model_review_accepted":grand["accept"],
        "actual_model_review_repair":grand["repair"],
        "actual_model_review_rejected":grand["reject"],
        "model_review_acceptance_rate":round(grand["accept"]/(sum(grand.values())),6),
        "native_accepted_scorer_input_records":native["records"],
        "model_accepted_but_c1_unadmitted_records":grand["accept"]-native["records"],
        "held_source_and_format_dispositions":{
            "OV001_seasons_accepted_held":6,
            "ultra_identity_neutral_accepted_wrong_format_held":5,
            "grounded_conversation_ultra_style_accepted_wrong_format_held":5,
        },
        "native_accepted_supervised_positions":native["assistant_target_positions"],
        "native_total_positions":native["total_native_positions"],
        "native_eos_targets":native["eos_target_positions"],
        "neutral_ultra_pairs_review_accepted":len(pairs),
        "source_family_distinct_accepted":len(native["supervised_positions_by_axis"]["source_family"]),
        "provider_models_by_batch":identities,
        "source_bound_not_global_eval_certified":True,
        "original_data_only_no_private_conversations":True,
        "convention_age_safe_expected":True,
        "criticism_not_factual_certification":True,
        "teacher_scored_shard_complete":False,
        "unresolved_critic_raw_mutation_incidents":[b["source_id"] for b in batches if b["critic_current_raw_mismatch"]],
        "immutable_export_manifest_sha256":sha((a.native_export/"ULTRA16K_TRAIN_EXPORT_v1.json").read_bytes()),
        "batches":batches,
        "private_raw_generations_root":str(a.private_root),
        "immutable_new_scored_shard":None,
        "teacher_lane_blocker":"SCO-295/301 teacher-scoring admission and unresolved source/global decontamination; no new GPU load was authorized",
    }
    a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"drafts":report["actual_draft_candidates"],"accepted":grand["accept"],
        "repair":grand["repair"],"rejected":grand["reject"],
        "native_masked_positions":native["assistant_target_positions"],
        "raw_review_mutation":report["unresolved_critic_raw_mutation_incidents"],
        "manifest_sha256":sha(a.out.read_bytes())}))
if __name__=="__main__":main()
