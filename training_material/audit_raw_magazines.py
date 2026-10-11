#!/usr/bin/env python3
"""Verify immutable private raw magazine acquisitions and create public-safe summary.

No OCR, PDF rendering, file editing, re-downloading, or tape interaction.
Compares every final file to its original source manifest and latest acquisition
ledger and hashes entire final scans. Partial downloads are NEVER counted.
"""
from __future__ import annotations
import argparse,hashlib,json,collections,pathlib,sys

def hash_file(path:pathlib.Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def audit(manifest:pathlib.Path,ledger:pathlib.Path,root:pathlib.Path)->dict:
    source=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    attempts=[json.loads(s) for s in ledger.read_text().splitlines() if s.strip()]
    key=lambda r:(r["publication"],r["issue_id"])
    if len({key(r) for r in source}) != len(source):
        raise ValueError("duplicate source manifest issue")
    by_id={key(r):r for r in source}
    latest={}
    for attempt in attempts:
        ident=key(attempt)
        if ident not in by_id:
            raise ValueError(f"unlisted downloaded issue: {ident}")
        latest[ident]=attempt
    totals=collections.Counter()
    by_title=collections.defaultdict(lambda:collections.Counter())
    failures=[]
    hashes=set()
    for ident,row in sorted(latest.items()):
        title,issue=ident
        src=by_id[ident]
        if row["status"] not in ("downloaded_verified","already_present_verified_size"):
            failures.append({"publication":title,"issue_id":issue,"status":row.get("status"),
                             "error_type":row.get("error_type")})
            continue
        if row.get("training_rights")!="not_cleared" or src["training_rights"]!="not_cleared":
            raise ValueError(f"training rights misclassified: {ident}")
        extension=pathlib.Path(src["filename"]).suffix.lower()
        if extension not in (".pdf",".cbz",".cbr",".zip"):
            raise ValueError(f"unsupported suffix: {ident}")
        path=root/title/(issue+extension)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing scan or symlink: {ident}")
        size=path.stat().st_size
        if size!=src["expected_bytes"] or size!=row.get("actual_bytes"):
            raise ValueError(f"download/ledger size mismatch: {ident}")
        with path.open("rb") as f:magic=f.read(8)
        if extension==".pdf" and not magic.startswith(b"%PDF-"):
            raise ValueError(f"not PDF: {ident}")
        if extension in (".cbz",".zip") and not magic.startswith(b"PK"):
            raise ValueError(f"not CBZ/ZIP: {ident}")
        if extension==".cbr" and not magic.startswith(b"Rar!\x1a\x07"):
            raise ValueError(f"not CBR/RAR: {ident}")
        digest=hash_file(path)
        if digest!=row.get("sha256"):
            raise ValueError(f"digest mismatch: {ident}")
        if digest in hashes:raise ValueError(f"duplicate scan bytes: {ident}")
        hashes.add(digest)
        totals["verified_files"]+=1;totals["verified_bytes"]+=size
        by_title[title]["verified_files"]+=1
        by_title[title]["verified_bytes"]+=size
    partials=[]
    if root.is_dir():
        for p in root.rglob("*.part"):
            if p.is_symlink():raise ValueError("symlink partial")
            partials.append({"publication":p.parent.name,"partial_bytes":p.stat().st_size})
    all_nintendo={int(x[1].removeprefix("issue_")) for x in latest if x[0]=="nintendo_power" and latest[x].get("status") in ("downloaded_verified","already_present_verified_size")}
    return {"schema_version":"t64-raw-magazine-audit-v1",
            "collection_date":"2026-10-11",
            "publication_coverage":{k:dict(v) for k,v in sorted(by_title.items())},
            "verified_files":totals["verified_files"],
            "verified_bytes":totals["verified_bytes"],
            "selected_source_candidates":len(source),
            "attempted_unique_issues":len(latest),
            "failed_source_attempts":failures,
            "partials":partials,
            "nintendo_power_issues_complete":len(all_nintendo),
            "nintendo_power_target_issues":160,
            "nintendo_power_missing_issue_ids":[n for n in range(1,161) if n not in all_nintendo],
            "copyright_status":"Private research originals only; AI training/redistribution rights NOT CLEARED",
            "scope":"Raw scan signature, byte length and SHA-256 verification only. This is NOT OCR, visual page audit or legal authorization."}

def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=pathlib.Path,required=True)
    ap.add_argument("--ledger",type=pathlib.Path,required=True)
    ap.add_argument("--root",type=pathlib.Path,required=True)
    ap.add_argument("--report",type=pathlib.Path,required=True)
    args=ap.parse_args()
    try:
        result=audit(args.manifest,args.ledger,args.root)
        if args.report.exists():raise ValueError("report exists, never overwrite")
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("nintendo_power_missing_issue_ids","failed_source_attempts")},indent=2))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as e:
        print("raw magazine audit failed: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
