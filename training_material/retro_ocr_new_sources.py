#!/usr/bin/env python3
"""Read-only second-ledger audit for newly acquired Sega/PlayStation magazine scans.

A new acquisition worker may concurrently append ledger events or write .part.
Only completed, stable SHA-256-matched final files enter the issue/page catalog.
Never reads .part, downloads, alters manifest, or merges ownership of ledgers.
"""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
import re

from retro_ocr_pipeline import issue_meta, stable_source, save_json, save_jsonl

SCHEMA="t64-retro-external-ledger-audit-v1"


def stable_lines(p):
    if not p.is_file() or p.is_symlink():
        raise ValueError("ledger/manifest missing or symlink")
    before=p.stat()
    data=p.read_bytes()
    after=p.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
        raise ValueError("ledger being updated; retry only after stable")
    if not data.endswith(b"\n"):
        raise ValueError("incomplete JSONL line; refuse unstable ledger snapshot")
    return [json.loads(line) for line in data.decode("utf8").splitlines() if line.strip()]


def audit(root, manifest_path, ledger_path, run_id):
    if not re.fullmatch("[a-zA-Z0-9_-]{6,80}",run_id):
        raise ValueError("invalid run id")
    manifest=stable_lines(manifest_path)
    ledger=stable_lines(ledger_path)
    lookup={(x["publication"],x["issue_id"]):x for x in manifest}
    if len(lookup)!=len(manifest):
        raise ValueError("duplicate source records in manifest")
    latest={}
    for item in ledger:
        ident=(item["publication"],item["issue_id"])
        if ident not in lookup:
            raise ValueError("unlisted source in ledger")
        latest[ident]=item
    issues=[];pages=[];failures=[]
    for ident,row in sorted(latest.items()):
        original=lookup[ident]
        if row.get("status") not in ("downloaded_verified","already_present_verified_size"):
            failures.append({"source_id":":".join(ident),"status":row.get("status"),
                             "error_type":row.get("error_type")})
            continue
        if original.get("cover_date")!=row.get("cover_date"):
            raise ValueError("manifest/ledger date mismatch")
        if original.get("training_rights")!="not_cleared" or row.get("training_rights")!="not_cleared":
            raise ValueError("rights were promoted without approval")
        if row["cover_date"]>"2002-09":
            raise ValueError("outside historical cutoff")
        if original.get("source_url")!=row.get("source_url"):
            raise ValueError("source URL mismatch")
        if original.get("expected_bytes")!=row.get("expected_bytes"):
            raise ValueError("manifest/ledger size mismatch")
        try:
            path,rel,h=stable_source(row,root)
            item=issue_meta(row,path,rel,h)
            issues.append(item)
            for i in range(1,(item["page_count"] or 0)+1):
                pages.append({"page_id":item["source_id"]+"@"+h[:16]+":p"+str(i).zfill(4),
                              "source_id":item["source_id"],"sha256":h,
                              "ordinal_1based":i,"printed_page":None,
                              "rights":"not_cleared","human_verified":False})
        except Exception as exc:
            failures.append({"source_id":":".join(ident),
                             "status":"verification_failed",
                             "error":type(exc).__name__+": "+str(exc)[:160]})
    if len({x["sha256"] for x in issues})!=len(issues):
        raise ValueError("duplicate content hashes in completed issue set")
    out=root/"derived_ocr"/"runs"/run_id
    out.mkdir(parents=True,exist_ok=False)
    save_jsonl(out/"issues.jsonl",issues)
    save_jsonl(out/"pages.jsonl",pages)
    summary={
        "schema":SCHEMA,"manifest_filename":manifest_path.name,
        "ledger_filename":ledger_path.name,
        "completed_in_ledger_snapshot":sum(x.get("status") in ("downloaded_verified","already_present_verified_size") for x in latest.values()),
        "issues_sha256_verified":len(issues),"page_ordinals":len(pages),
        "source_bytes_verified":sum(x["byte_length"] for x in issues),
        "publication_counts":dict(collections.Counter(x["publication"] for x in issues)),
        "source_errors":failures,"raw_readonly":True,"training_rights":"not_cleared",
        "page_visual_completeness":"not_yet_checked",
        "source_dates_provenance":"manifest cover dates; verify historical release separately",
    }
    save_json(out/"audit.json",summary)
    print(json.dumps({"run_directory":str(out),"summary":summary},indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--ledger",type=Path,required=True)
    ap.add_argument("--run-id",required=True)
    args=ap.parse_args()
    root=args.private_root.resolve()
    if args.manifest.parent.resolve()!=root or args.ledger.parent.resolve()!=root:
        raise ValueError("source files must be inside private acquisition workspace")
    audit(root,args.manifest,args.ledger,args.run_id)


if __name__=="__main__":
    main()
