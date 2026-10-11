#!/usr/bin/env python3
"""Read-only private archive selection -> periodical source scout and review queue.

Never downloads scans, logs in, or modifies Nintendo Power acquisition state.
Only metadata from an existing user's private archive catalog is used.
Metadata-only report is safe for git; selected issue identifiers and OCR filenames
stay in the private, create-only queue. Availability is catalog-listed, NOT a
claim that a download was successfully retrieved or authorized for model training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import sys

CUTOFF = "2002-09"
REGISTRY = [
    dict(id="nintendo_power", title="Nintendo Power", priority=1, why="Native N64 and Nintendo guides, era dialogue, game secrets", source="https://www.retromags.com/files/category/97-nintendo-power/", catalog_scope="all_285_issues", catalog_note="285 preserved files; only issues 1-160 fit Sep 2002 cutoff", acquisition="public_catalog_manual_file_access", rights="research_review_only"),
    dict(id="computer_gaming_world", title="Computer Gaming World", priority=2, why="PC game reviews, DOS/Windows performance, 1990s prose", source="https://www.cgwmuseum.org/galleries/index.php?id=500&pub=0&year=0", catalog_scope="1981_2006_run", catalog_note="Museum lists PDFs for complete run, including era cutoff", acquisition="publisher_archive_public_pdf", rights="copyright_review"),
    dict(id="tips_and_tricks", title="Tips & Tricks", priority=2, why="Console cheat codes and walkthroughs", source="https://www.retromags.com/magazines/usa/tips-and-tricks/", catalog_scope="150_issue_records", catalog_note="148 preserved plus 2 rescan needed across all years", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="electronic_gaming_monthly", title="Electronic Gaming Monthly", priority=2, why="Reviews, game culture, multi-writer style and 1996-2002 conversation", source="https://www.retromags.com/files/category/99-electronic-gaming-monthly/", catalog_scope="263_download_files", catalog_note="Preservation not limited to 2002; enforce cutoff", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="gamepro", title="GamePro", priority=2, why="Play tips, lighthearted console persona, Nintendo + competitors", source="https://www.retromags.com/files/category/100-gamepro/", catalog_scope="269_download_files", catalog_note="Preserved file catalog all years, not era-filtered", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="next_generation", title="Next Generation / NextGen", priority=2, why="Industry and technical editorial tone, strategic commentary", source="https://www.retromags.com/magazines/usa/next-generation/", catalog_scope="56_pre_rename_issues", catalog_note="56 preserved, later NextGen title includes 29 separate catalog issues", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="nextgen", title="NextGen", priority=3, why="1999-2001 technical gaming and industry discussions", source="https://www.retromags.com/magazines/usa/nextgen/", catalog_scope="29_issues", catalog_note="28 preserved, 1 rescan needed", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="nintendo_fun_club", title="Nintendo Fun Club News", priority=3, why="Original Nintendo period language preceding Nintendo Power", source="https://www.retromags.com/files/category/120-nintendo-fun-club-newsletter/", catalog_scope="seven_issues", catalog_note="7 download files for 1987-88", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="ultra_game_players", title="Ultra Game Players", priority=3, why="N64-centric enthusiastic gamer voice", source="https://www.retromags.com/magazines/usa/ultra-game-players/", catalog_scope="selected_1996_1998", catalog_note="Catalog issue list; numbers are not verified by this scout", acquisition="public_catalog_manual_file_access", rights="copyright_review"),
    dict(id="pc_gamer_us", title="PC Gamer US", priority=3, why="PC/DOS/Windows gaming know-how", source="https://www.retromags.com/magazines/usa/pc-gamer/", catalog_scope="412_issues", catalog_note="Mixed missing/preserved/not allowed statuses; respect restrictions", acquisition="catalog_only_for_disallowed", rights="copyright_review"),
    dict(id="n64_magazine_uk", title="N64 Magazine (UK)", priority=3, why="N64-specific British journalistic voice and strategy", source="https://www.retromags.com/magazines/uk/n64/", catalog_scope="59_issues", catalog_note="Only 2 preserved and 5 scanning in this catalog, most missing", acquisition="secondary_preservation_search", rights="copyright_review"),
    dict(id="edge_uk", title="Edge UK", priority=4, why="Analytical games writing", source="https://www.retromags.com/magazines/uk/edge/", catalog_scope="421_issues", catalog_note="Many not allowed; do not seek bypass copies", acquisition="permission_first", rights="restricted_or_review"),
    dict(id="mean_machines_uk", title="Mean Machines UK", priority=4, why="Early console audience and 1990s voice", source="https://www.retromags.com/magazines/uk/mean-machines/", catalog_scope="24_issues", catalog_note="24 missing on Retromags; seek rights-holder/preservation assistance", acquisition="catalog_only", rights="copyright_review"),
]
ALTERNATES = [
    dict(id="vghf", name="Video Game History Foundation Digital Archive", url="https://archive.gamehistory.org/",
         scope="Full-text magazine search and library collection", policy="research_private_study_default", bulk_download="not_assumed"),
    dict(id="hit_save", name="Hit Save! Nintendo Power collection", url="https://archive.hitsave.org/nintendo-power",
         scope="Independent issue list and preservation record", policy="copyright_review", bulk_download="not_assumed"),
    dict(id="cgw_museum", name="Computer Gaming World Museum", url="https://www.cgwmuseum.org/",
         scope="Original public PDF magazine issues", policy="rights_review", bulk_download="not_assumed"),
    dict(id="reetroz", name="Reetroz read-only magazine viewer", url="https://reetroz.com/",
         scope="Visual browser-accessible discovery across 115 titles", policy="browser_reading_only", bulk_download="not_assumed"),
]
def catalog(selection: dict) -> tuple[dict, list[dict]]:
    rows=selection.get("selected")
    if not isinstance(rows,dict):
        raise ValueError("selected must be object")
    queue=[];issues=set();ocr_count=0;ocr_bytes=0
    for raw_issue,entry in sorted(rows.items(),key=lambda v:int(v[0])):
        issue=int(raw_issue)
        if issue<1 or issue>160 or issue in issues:
            raise ValueError(f"out-of-range or duplicate issue: {issue}")
        if entry.get("issue")!=issue:
            raise ValueError(f"mismatched issue: {issue}")
        date=entry.get("cover_date")
        if not isinstance(date,str) or not (len(date)==7 and date[4]=="-" and "1988-01"<=date<=CUTOFF):
            raise ValueError(f"invalid or post-era cover date: {issue}")
        files=entry.get("djvu")
        if not isinstance(files,dict) or not files.get("name"):
            raise ValueError(f"missing OCR selection for issue {issue}")
        numbytes=files.get("size")
        if not isinstance(numbytes,int) or numbytes<0:
            raise ValueError(f"invalid OCR size for issue {issue}")
        if not isinstance(entry.get("identifier"),str) or not entry["identifier"]:
            raise ValueError(f"missing archive ID for issue {issue}")
        issues.add(issue)
        ocr_count+=1;ocr_bytes+=numbytes
        queue.append({
            "publication_id":"nintendo_power", "issue":issue, "cover_date":date,
            "archive_item_id":entry["identifier"], "ocr_filename":files["name"],
            "listed_ocr_bytes":numbytes, "selected_by_existing_agent":True,
            "source_format":"IA_DjVuTXT", "source_status":"catalog_listed_not_download_verified",
            "private_study_flag":True, "training_rights":"not_cleared",
            "download_attempted_by_this_script":False
        })
    gaps=sorted(set(range(1,161))-issues)
    reported=selection.get("gaps",[])
    if set(gaps)!=set(reported):
        raise ValueError(f"selected gaps and preexisting gap report differ: {gaps} vs {reported}")
    stats={"scope":"Nintendo Power 1-160 through 2002-09",
           "target_issues":160, "selected_issue_records":len(queue),
           "missing_issue_numbers":gaps, "selection_coverage_fraction":round(len(queue)/160,4),
           "selected_with_listed_ocr":ocr_count, "total_listed_ocr_bytes":ocr_bytes,
           "issues_flagged_weak_text":len(selection.get("weak_text",[])),
           "publication_rights":"copyright_review; private research collection does not itself grant model-training rights"}
    return stats,queue

def make_report(selection:dict)->tuple[dict,list[dict]]:
    stats,queue=catalog(selection)
    result={"schema_version":"t64-retro-periodical-source-scout-v1",
            "as_of":"2026-10-11", "persona_cutoff":"2002-09-30",
            "owner_scope":"User-directed private research; retain source rights and repository nonredistribution checks",
            "nintendo_power_local_selection":stats,"public_source_registry":REGISTRY,
            "research_portals":ALTERNATES,
            "limitations":["Catalog files and OCR byte sizes are metadata; no download or OCR quality verification by this script.",
                           "Publication wide issue counts are NOT the number of issues before September 2002.",
                           "Public reading/scanning/preservation does not automatically authorize AI training or redistributing copyrighted text.",
                           "Non-allowed categories should not be bypassed.",
                           "Full source texts, session cookies and private archive IDs belong in user private workspace only."],
            "steering_default":"Complete Nintendo Power OCR availability and four missing issues first; broaden CGW, EGM, GamePro, Tips & Tricks and Next Generation in parallel via metadata-only catalogs."}
    return result,queue

def main(argv:list[str]|None=None)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection",type=Path,required=True)
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--private-queue",type=Path,required=True)
    args=ap.parse_args(argv)
    try:
        selection=json.loads(args.selection.read_text())
        report,queue=make_report(selection)
        if args.report.exists() or args.private_queue.exists():
            raise ValueError("destination exists; refusing overwrite")
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.private_queue.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
        with args.private_queue.open("x",encoding="utf-8") as f:
            for record in queue:f.write(json.dumps(record,sort_keys=True)+"\n")
        print(json.dumps({"selected":report["nintendo_power_local_selection"]["selected_issue_records"],
            "gaps":report["nintendo_power_local_selection"]["missing_issue_numbers"],
            "listed_ocr_bytes":report["nintendo_power_local_selection"]["total_listed_ocr_bytes"],
            "other_publications":len(REGISTRY)-1,"training_rights_cleared":False},indent=2))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f"source scout failed: {exc}",file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
