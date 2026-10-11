#!/usr/bin/env python3
"""Create-only eight-page Sega/Dreamcast interior review packet from verified audit."""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path

from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl

SCHEMA="t64-retro-sega-interior-v1"


def choose(issues):
    rows=[]
    for issue in sorted(issues,key=lambda x:(x["publication"],x["issue_id"])):
        if issue["errors"] or issue["page_count"] is None or issue["page_count"]<10:
            continue
        for fraction,hypothesis in ((0.24,"review_or_preview_candidate"),(0.71,"editorial_or_ad_candidate")):
            n=max(3,min(issue["page_count"]-2,round(issue["page_count"]*fraction)))
            rows.append({
                "source_id":issue["source_id"],"source_sha256":issue["sha256"],
                "cover_date":issue["cover_date"],"publication":issue["publication"],
                "issue_id":issue["issue_id"],"ordinal_1based":n,
                "page_count":issue["page_count"],
                "page_id":issue["source_id"]+"@"+issue["sha256"][:16]+":p"+str(n).zfill(4),
                "page_type_hypothesis":hypothesis,
                "printed_page_number":None,"page_type_human_verified":None,
                "rights":"not_cleared",
            })
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--run-id",required=True)
    args=ap.parse_args()
    audit=args.private_root.resolve()/"derived_ocr"/"runs"/args.run_id
    issues=load_jsonl(audit/"issues.jsonl")
    rows=choose(issues)
    if len(rows)!=8:
        raise ValueError("expect 4 completed issues x 2 interior pages; got "+str(len(rows)))
    save_jsonl(audit/"interior_packet.jsonl",rows)
    save_jsonl(audit/"manual_review_assignments.jsonl",[
        {**x,"reviewer":None,"reference_text":None,
         "status":"awaiting_human_review","cheat_codes_exact":None,
         "pii_checked":False,"reading_order":None}
        for x in rows])
    save_json(audit/"interior_packet_summary.json",{
        "schema":SCHEMA,"pages":len(rows),"issues":len(issues),
        "publication_page_counts":dict(collections.Counter(x["publication"] for x in rows)),
        "human_references":0,"quality_metrics":"not yet measured",
        "source_rights":"not_cleared",
    })
    print("Selected verified source pages:",len(rows))


if __name__=="__main__":
    main()
