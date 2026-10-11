#!/usr/bin/env python3
"""Bounded Internet Archive metadata-only discovery for other retro periodicals.

No issue text/PDF downloads. Reads IA public advancedsearch JSON at <=1 query
per publication, max 60 metadata results per query; writes create-only private
candidate IDs and a public aggregate report with truthful candidate caveats.
Does not infer issue coverage or machine-learning training permission.
"""
from __future__ import annotations
import argparse,json,urllib.parse,urllib.request
from pathlib import Path
import sys,time

TITLES = [
 ("computer_gaming_world","Computer Gaming World"),
 ("electronic_gaming_monthly","Electronic Gaming Monthly"),
 ("gamepro","GamePro"),
 ("tips_and_tricks","Tips and Tricks"),
 ("next_generation","Next Generation"),
 ("n64_magazine_uk","N64 Magazine"),
 ("pc_gamer","PC Gamer"),
 ("ultra_game_players","Ultra Game Players"),
]
def lookup(title:str,rows:int=60)->dict:
    query='title:("'+title+'") AND mediatype:texts'
    url="https://archive.org/advancedsearch.php?"+urllib.parse.urlencode(
        {"q":query,"fl[]":"identifier","rows":rows,"page":1,"output":"json"})
    request=urllib.request.Request(url,headers={"User-Agent":"Tensor64 periodical metadata scout/1.0"})
    with urllib.request.urlopen(request,timeout=15) as fh:
        root=json.load(fh)
    block=root["response"]
    return {"query":query,"numFound":int(block["numFound"]),
            "sampled_identifier_count":len(block.get("docs",[])),
            "sampled_identifiers":[x["identifier"] for x in block.get("docs",[]) if isinstance(x.get("identifier"),str)]}
def run(report:Path,private:Path)->dict:
    if report.exists() or private.exists(): raise ValueError("destination exists, refusing overwrite")
    raw={};summary={}
    for index,(key,title) in enumerate(TITLES):
        try:
            item=lookup(title)
            raw[key]=item
            summary[key]={"search_title":title,"archive_item_candidates":item["numFound"],
                          "identifiers_sampled":item["sampled_identifier_count"],
                          "status":"metadata_query_success","availability":"not_verified"}
        except Exception as exc:
            raw[key]={"error_type":type(exc).__name__}
            summary[key]={"search_title":title,"status":"metadata_query_failed",
                          "availability":"unknown","error_type":type(exc).__name__}
        if index+1 < len(TITLES):time.sleep(0.4)
    result={"schema_version":"t64-retro-archive-discovery-v1",
            "catalog_date":"2026-10-11","research_scope":"Nintendo64/retro magazines published through September 2002",
            "sources":summary,
            "limits":"Advancedsearch title results may contain duplicate item versions, other years, loose title matches, inaccessible scans, or non-issue items; these counts are candidate identifiers, NOT preserved issues or download-validated magazines.",
            "copyright":"Reading/catalog presence does not establish redistribution or ML training license."}
    report.parent.mkdir(parents=True,exist_ok=True)
    private.parent.mkdir(parents=True,exist_ok=True)
    with report.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    with private.open("x") as f:json.dump(raw,f,indent=2,sort_keys=True);f.write("\n")
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--private",type=Path,required=True)
    args=ap.parse_args()
    try:
        print(json.dumps(run(args.report,args.private)["sources"],indent=2))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print("metadata discovery failed: "+str(exc),file=sys.stderr);raise SystemExit(2)
