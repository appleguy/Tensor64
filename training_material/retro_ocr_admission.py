#!/usr/bin/env python3
"""Make an immutable, private page-level provenance and temporal-policy index.

This is NOT a training manifest. Source-date alone never licenses magazine
content. Every page remains unreviewed; later-added archive credit pages get
an explicit non-period flag rather than being silently deleted.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from retro_ocr_pipeline import load_jsonl,save_json,save_jsonl


def build(root, audits, exclusion_run, output_run):
    pages=[]
    seen=set()
    for run in audits:
        incoming=load_jsonl(root/"derived_ocr"/"runs"/run/"pages.jsonl")
        for row in incoming:
            key=row["page_id"]
            if key in seen:
                raise ValueError("duplicate page identifier")
            seen.add(key)
            pages.append(row)
    exclusions=load_jsonl(root/"derived_ocr"/"runs"/exclusion_run/
                           "probable_nonperiod_archive_pages.jsonl")
    by_page={}
    for row in exclusions:
        key=row["page_id"]
        if key not in seen or key in by_page:
            raise ValueError("unmatched or duplicate exclusion")
        if row["source_sha256"] != next(p["sha256"] for p in pages if p["page_id"]==key):
            raise ValueError("source hash mismatch")
        if row["human_verified"] is not False:
            raise ValueError("not an unreviewed exclusion")
        by_page[key]=row
    output=root/"derived_ocr"/"runs"/output_run
    if output.exists():
        raise ValueError("output run already exists")
    output.mkdir(parents=True,exist_ok=False)
    results=[]
    for row in pages:
        excluded=by_page.get(row["page_id"])
        results.append({
            "schema":"t64-retro-page-admission-v1",
            "page_id":row["page_id"],"source_id":row["source_id"],
            "source_sha256":row["sha256"],"ordinal_1based":row["ordinal_1based"],
            "page_role_candidate":("external_digitizer_credit" if excluded else "unreviewed"),
            "source_is_historical_2002_content":"unreviewed" if not excluded else False,
            "archive_credit_reference_family":excluded["reference_family"] if excluded else None,
            "human_review_status":"pending",
            "printed_page_number":None,
            "may_enter_period_knowledge":False,
            "may_enter_training":False,
            "rights":"not_cleared",
            "retained_for_original_provenance":True,
        })
    save_jsonl(output/"page_level_temporal_admission.jsonl",results)
    save_json(output/"page_level_temporal_summary.json",{
        "schema":"t64-retro-page-admission-v1",
        "source_audits":audits,
        "pages_indexed":len(results),
        "known_later_archive_credit_candidates":len(by_page),
        "other_unreviewed_pages":len(results)-len(by_page),
        "pages_authorized_for_period_knowledge":0,
        "pages_authorized_for_training":0,
        "original_scans_mutated":False,
        "rights":"not_cleared",
    })


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--source-runs",nargs="+",required=True)
    ap.add_argument("--exclude-run",required=True)
    ap.add_argument("--output-run",required=True)
    x=ap.parse_args()
    build(x.private_root.resolve(),x.source_runs,x.exclude_run,x.output_run)
