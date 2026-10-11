#!/usr/bin/env python3
"""Private, source-time-aware 2002-era fact/advertising/rumor leads.

Outputs original short paraphrases and provenance metadata, never magazine
verbatim OCR. Human validation and rights review remain explicitly pending.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl

# Relative to snapshots. External sources have publication-date constraints.
CASES=(
    ("project_ares_1999_editorial_preview","official_dreamcast_us:issue_001",30,
     "1999-09","editorial_preview","period_preview",False,
     "A Sega Dreamcast magazine preview uses the provisional Project Ares name; its Phantasy Star connection is framed as speculation.",
     [("1999-09-10","translated_period_interview","https://shmuplations.com/skiesofarcadia/")]),
    ("project_ares_became_skies_of_arcadia","official_dreamcast_us:issue_001",30,
     "2000-10-06","identity_resolution","corroborated_by_contemporary_reporting",True,
     "Project Ares eventually became Skies of Arcadia; the earlier Phantasy Star sequel rumors were not the game's released identity.",
     [("2000-10-06","contemporary_GameSpot_preview","https://www.gamespot.com/articles/skies-of-arcadia-preview/1100-2540019/")]),
    ("half_life_dreamcast_advertised","official_dreamcast_us:issue_007",30,
     "2000-09","advertisement","marketing_claim_only",False,
     "An advertisement promoted Half-Life for Dreamcast with a projected fall 2000 window, not evidence of shipment.",
     []),
    ("half_life_dreamcast_canceled_by_2002","official_dreamcast_us:issue_007",30,
     "2001-07-31","release_status_resolution","corroborated_by_contemporary_reporting",True,
     "Despite the prior Dreamcast advertisement, the Half-Life port was canceled and never commercially released.",
     [("2001-06-15","contemporary_Shacknews_report","https://www.shacknews.com/article/14531/half-life-dreamcast-cancelled"),
      ("2001-07-31","contemporary_GameSpot_report","https://www.gamespot.com/articles/half-life-for-the-dreamcast-officially-cancelled/1100-2776155/")]),
    ("hook_ad_reviews_are_external_quoted_blurbs","electronic_gaming_monthly:issue_039",47,
     "1992-10","advertisement","visual_only",False,
     "An EGM scan contains a publisher advertisement with quoted praise from other publications, not an EGM editorial review.",
     []),
    ("saturn_virtua_cop_review_opinion","sega_saturn_magazine:issue_002",71,
     "1995-12","editorial_review","visual_only",False,
     "A period Saturn magazine's review assigns Virtua Cop an overall 96% score, an editorial opinion rather than an objective quality measure.",
     []),
    ("saturn_torico_index_spelling_dispute","sega_saturn_magazine:issue_019",72,
     "1997-05","editorial_review","visually_derived_index_conflict",False,
     "The scanned Saturn review heading reads Torico, while a later online catalogue index spells the entry Torino.",
     [("2021-11","later_catalogue_index","https://outofprintarchive.com/catalogue/officialsegasaturnmagazine/OSSM19.html")]),
)

def create(root, audit_runs, roi_run, output_run):
    sources={}
    for run in audit_runs:
        for s in load_jsonl(root/"derived_ocr"/"runs"/run/"issues.jsonl"):
            if s["source_id"] in sources:
                raise ValueError("duplicate issue source")
            sources[s["source_id"]]=s
    pages={r["page_id"]:r for r in load_jsonl(
        root/"derived_ocr"/"runs"/roi_run/"roi_reference_assignments.jsonl")}
    pagebykey={(r["source_id"],r["physical_page_ordinal_1based"]):r for r in pages.values()}
    seen=set()
    rows=[]
    for claim,source_id,ordinal,known_at,kind,status,has_contemporary,outcome,external in CASES:
        if claim in seen:
            raise ValueError("duplicate claim ID")
        seen.add(claim)
        issue=sources[source_id]
        region=pagebykey[(source_id,ordinal)]
        if issue["sha256"]!=region["source_sha256"] or issue["cover_date"]>"2002-09":
            raise ValueError("original issue outside cutoff / hash mismatch")
        if known_at[:7]>"2002-09":
            raise ValueError("post-cutoff claim cannot enter period worldview")
        if has_contemporary and not any(e[1].startswith("contemporary_") for e in external):
            raise ValueError("contemporaneous status lacks contemporaneous corroboration")
        for pubdate,label,url in external:
            if label.startswith("contemporary_") and pubdate>known_at:
                raise ValueError("anachronistic evidence")
        rows.append({
            "schema":"t64-retro-temporal-claims-v1",
            "claim_id":claim,"as_of":known_at,"source_cover_date":issue["cover_date"],
            "source_id":source_id,"source_sha256":issue["sha256"],
            "physical_page_ordinal_1based":ordinal,"page_id":region["page_id"],
            "printed_folio_verified":False,"source_region_id":region["region_id"],
            "proposition":outcome,"source_kind":kind,"confidence_class":status,
            "contemporary_external_corroboration":has_contemporary,
            "external_references":[{"published":pubdate,"kind":label,"url":url}
                                   for pubdate,label,url in external],
            "possible_time_leakage":any(e[0][:7]>"2002-09" for e in external),
            "human_source_review":"pending","rights":"not_cleared",
            "automated_period_retrieval_admitted":False,
            "model_training_admitted":False,
        })
    out=root/"derived_ocr"/"runs"/output_run
    if out.exists():
        raise ValueError("claim index already exists")
    out.mkdir(parents=True,exist_ok=False)
    save_jsonl(out/"source_time_claim_leads.jsonl",rows)
    save_json(out/"claim_summary.json",{
        "schema":"t64-retro-temporal-claims-v1",
        "claims":len(rows),"with_contemporary_corroboration":sum(
            r["contemporary_external_corroboration"] for r in rows),
        "claim_types":dict(Counter(r["source_kind"] for r in rows)),
        "human_verified_original_page_claims":0,
        "approved_model_training_examples":0,
        "automated_retrieval_admissions":0,
        "right_to_train":"not_cleared",
    })
    print(json.dumps({"claims":len(rows),"source_time_index":str(out/"source_time_claim_leads.jsonl")},indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--output-run",required=True)
    args=ap.parse_args()
    create(args.private_root.resolve(),("20261011T1644Z_audit3","20261011_i06_sega01"),
           "20261011_i09_independent_roi01",args.output_run)


if __name__=="__main__":
    main()
