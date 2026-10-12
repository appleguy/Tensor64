#!/usr/bin/env python3
"""Owner-scoped private-research admission, separate from release-rights approval.

Verifies immutable corpus and held-out integrity with the existing static
KV queue auditor. Does NOT invent rights clearance or authorize a job launch
without runtime resource checks. No data writes except an explicit create-only
audit report. Never changes historic rights ledgers or train/eval binaries.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
REPO_ROOT=Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:sys.path.insert(0,str(REPO_ROOT))
from experiments.t64_quality.audit_matched_kv_admission import audit as static_audit, sha256

ALLOWED_SCHEMA="t64-owner-private-training-authorization-v1"
SCOPE="PERSONAL_PRIVATE_RESEARCH_ONLY"
REQUIRED_SOURCES={
    "HuggingFaceFW/fineweb-edu",
    "roneneldan/TinyStories",
    "yahma/alpaca-cleaned",
    "Tensor64 existing synthetic retro persona corpus",
    "Tensor64 original Ultra SFT research candidates",
    "Private acquired retro periodical research library",
}
REQUIRED_SAFEGUARDS=(
    "never train on the immutable 120-case or 40-case evaluation",
    "never describe known contaminated validation as fully independent",
    "model release must be retrained and separately approved",
)

def authorize(queue:Path, authorization:Path, runtime_probe=False)->dict:
    auth=json.loads(authorization.read_text())
    errors=[]
    if auth.get("schema")!=ALLOWED_SCHEMA:errors.append("unknown authorization schema")
    if auth.get("authorized_scope")!=SCOPE:errors.append("not private research")
    if auth.get("owner_research_use_authorized") is not True:errors.append("owner has not authorized research")
    if set(auth.get("permitted_source_families",[]))!=REQUIRED_SOURCES:
        errors.append("source-family scope mismatch")
    policies=auth.get("release_policy",{})
    for field in ("publication_or_distribution_authorized","commercial_use_authorized",
                  "public_checkpoint_or_weights_authorized","source_text_redistribution_authorized"):
        if policies.get(field) is not False:errors.append(field+" must be false")
    if not policies.get("release_training_requires"):errors.append("missing independent release conditions")
    for field in ("independent_copyright_or_chain_of_title_proven",
                  "record_level_provenance_complete","validation_disjointness_proven",
                  "human_gold_review_of_SFT_complete","legal_opinion_provided"):
        if auth.get("verification_claims",{}).get(field) is not False:
            errors.append("fabricated provenance approval: "+field)
    guards=auth.get("safeguards_to_retain",[])
    for guard in REQUIRED_SAFEGUARDS:
        if guard not in guards:errors.append("omitted essential safeguard: "+guard)
    if auth.get("changes_existing_rights_ledger") is not False:
        errors.append("must not rewrite historic rights audits")
    static=static_audit(queue,probe_runtime=runtime_probe)
    if not static["static_checks_pass"]:errors+=static["errors"]
    if runtime_probe and static["runtime_tokenizer"].get("working") is not True:
        errors.append("tokenizer runtime not ready")
    return {
      "schema":"t64-owner-private-research-admission-audit-v1",
      "authorization_sha256":sha256(authorization),
      "queue_sha256":sha256(queue),
      "owner_scope":auth.get("authorized_scope"),
      "source_families":sorted(REQUIRED_SOURCES),
      "static_inputs_verified":static["static_checks_pass"],
      "holdout_locks_checked":static["static_checks_pass"],
      "research_data_admitted":not errors,
      "release_provenance_cleared":False,
      "independent_validation_proven":False,
      "source_rights_ledger_status":"PENDING_NOT_CLEARED",
      "research_training_may_be_considered_if_resources_are_safe":not errors,
      "launch_authorized_by_this_audit":False,
      "training_started":False,
      "errors":errors,
      "caveat":"Private owner research authorization supersedes paperwork prelaunch gating for exploratory studies, but not data integrity, held-out separation, host safety, actual source licenses or release rules.",
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--queue",type=Path,required=True)
    p.add_argument("--authorization",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--probe-runtime",action="store_true")
    a=p.parse_args()
    if a.output.exists():raise SystemExit("create-only report already exists")
    result=authorize(a.queue,a.authorization,runtime_probe=a.probe_runtime)
    with a.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("OWNER_RESEARCH_DATA_ADMITTED" if result["research_data_admitted"]
          else "RESEARCH_DATA_BLOCKED",len(result["errors"]),"errors",
          "TRAINING_NOT_LAUNCHED")
    if result["errors"]:raise SystemExit(2)

if __name__=="__main__":main()
