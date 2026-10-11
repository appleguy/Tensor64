"""Candidate-only scanner credit detector. No source files modified."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from retro_ocr_pipeline import load_jsonl,save_json,save_jsonl
from retro_ocr_scan_quality import ham_hex

REFERENCE_HASHES={
    "retromags_black": "0c0f03071706450b",
    "early_scanner_credit": "36d2f2834e97b7af",
    "retromags_blue_collage": "333db36fbfb3c625",
    "retromags_blue_text": "ec333386332f2829",
}

def nearest_reference(dhash):
    return min(((ham_hex(dhash,h),name) for name,h in REFERENCE_HASHES.items()),
               key=lambda pair:pair[0])

def is_archive_colophon_candidate(x):
    stats=x.get("page_stats")
    return bool(stats and x["status"]=="ok" and
        x["publication"]=="nintendo_power" and
        x["page_ordinal_1based"]==x["source_page_count"] and
        nearest_reference(stats["dhash64"])[0]<=3)

def make_candidate(x):
    if not is_archive_colophon_candidate(x):
        return None
    return {
        "schema":"t64-retro-colophon-v1",
        "source_id":x["source_id"],
        "source_sha256":x["source_sha256"],
        "page_id":x["page_id"],
        "page_ordinal_1based":x["page_ordinal_1based"],
        "visual_dhash64":x["page_stats"]["dhash64"],
        "reference_distance":nearest_reference(x["page_stats"]["dhash64"])[0],
        "reference_family":nearest_reference(x["page_stats"]["dhash64"])[1],
        "content_class":"probable_external_archive_credit_page",
        "period_knowledge_admission":"blocked_pending_human_review",
        "retain_scan_provenance":True,
        "human_verified":False,
        "training_rights":"not_cleared",
    }

def run(root, quality_run, target_run):
    source=root/"derived_ocr"/"runs"/quality_run
    dest=root/"derived_ocr"/"runs"/target_run
    if dest.exists():
        raise ValueError("refusing output overwrite")
    records=load_jsonl(source/"sampled_quality_pages.jsonl")
    candidates=[make_candidate(x) for x in records]
    candidates=[x for x in candidates if x is not None]
    if len({x["page_id"] for x in candidates})!=len(candidates):
        raise ValueError("duplicate page attribution")
    dest.mkdir(parents=True,exist_ok=False)
    save_jsonl(dest/"probable_nonperiod_archive_pages.jsonl",candidates)
    summary={
        "schema":"t64-retro-colophon-v1",
        "sampled_pages":len(records),"candidates":len(candidates),
        "nintendo_power_candidate_pages":len(candidates),
        "reference_visually_inspected_issues":["001","008","009","012","115","128"],
        "reference_families":dict((k,sum(r["reference_family"]==k for r in candidates))
                                  for k in REFERENCE_HASHES),
        "classification":"visually corroborated families; per-issue human review pending",
        "originals_preserved":True,"period_knowledge_export":"blocked",
        "training_rights":"not_cleared",
    }
    save_json(dest/"colophon_summary.json",summary)
    print(json.dumps(summary,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--private-root",type=Path,required=True)
    parser.add_argument("--quality-run",required=True)
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    run(args.private_root.resolve(),args.quality_run,args.run_id)


if __name__=="__main__":
    main()
