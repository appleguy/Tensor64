#!/usr/bin/env python3
"""Acquire publicly downloadable, unmodified retro magazine PDFs/CBZs for private research.

STRICT SEPARATION: original raw scans live outside Git, no OCR, training or z-archive
write operations. Resumable at file boundary with curl partials. No bypass for
inaccessible, private, dark, or login-required sources. One transfer at a time.
Every candidate must include source URL, era date, declared metadata size and
a training_rights=not_cleared marker. Results are append-only JSONL.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, time
from urllib.parse import urlparse
MAX_FILE = 500 * 1024 * 1024
ALLOWED = (".pdf", ".cbz", ".cbr", ".zip")
DATE = re.compile(r"^(?:19\d\d|200[0-2])-(?:0[1-9]|1[0-2])$")
ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,95}$")
def check(row):
    required = {"publication", "issue_id", "cover_date", "source_url",
                "filename", "expected_bytes", "training_rights"}
    if not isinstance(row,dict) or not required <= row.keys():
        raise ValueError("missing required manifest fields")
    if not ID.fullmatch(row["publication"]):
        raise ValueError("invalid publication")
    if not ID.fullmatch(row["issue_id"]):
        raise ValueError("invalid issue_id")
    if not DATE.fullmatch(row["cover_date"]) or row["cover_date"] > "2002-09":
        raise ValueError("out of era or invalid cover date")
    if row["training_rights"] != "not_cleared":
        raise ValueError("raw acquisition manifest must not assert training rights")
    url = urlparse(row["source_url"])
    if url.scheme != "https" or url.netloc not in ("archive.org","www.archive.org","cgwmuseum.org","www.cgwmuseum.org"):
        raise ValueError("source is not on an explicitly allowlisted public archive")
    name = row["filename"]
    if not isinstance(name,str) or name in (".","..") or not name.endswith(ALLOWED) or "/" in name or "\\" in name:
        raise ValueError("unsafe or unsupported filename")
    size = row["expected_bytes"]
    if not isinstance(size,int) or size < 2048 or size > MAX_FILE:
        raise ValueError("missing/out-of-bounds declared size")
    return row
def manifest_rows(path):
    rows=[];keys=set()
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip():continue
        try: row=check(json.loads(line))
        except (ValueError,TypeError,KeyError) as e:raise ValueError(f"{path}:{n}: {e}") from e
        key=(row["publication"],row["issue_id"])
        if key in keys:raise ValueError("duplicate issue id")
        keys.add(key);rows.append(row)
    if not rows:raise ValueError("empty manifest")
    return rows
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def acquire(row,root,timeout):
    pub=row["publication"]
    sub=root/pub
    sub.mkdir(parents=True,exist_ok=True)
    ext=pathlib.Path(row["filename"]).suffix.lower()
    dest=sub/(row["issue_id"] + ext)
    part=dest.with_suffix(dest.suffix+".part")
    output={"publication":pub,"issue_id":row["issue_id"],
            "cover_date":row["cover_date"],"source_url":row["source_url"],
            "source_filename":row["filename"],"expected_bytes":row["expected_bytes"],
            "destination_relative":str(dest.relative_to(root)),
            "training_rights":"not_cleared","status":"error"}
    try:
        if dest.exists():
            if dest.is_symlink() or dest.stat().st_size!=row["expected_bytes"]:
                raise ValueError("existing final file mismatches expected size")
            output.update(status="already_present_verified_size",actual_bytes=dest.stat().st_size,sha256=digest(dest))
            return output
        if part.is_symlink():raise ValueError("partial file is symlink")
        call=["curl","--fail","--location","--silent","--show-error",
              "--connect-timeout","15","--max-time",str(timeout),
              "--retry","1","--continue-at","-","--output",str(part),
              "--user-agent","Tensor64-Private-Archive-Research/1.0",row["source_url"]]
        run=subprocess.run(call,capture_output=True,text=True,timeout=timeout+20)
        if run.returncode:raise ValueError(f"curl exit {run.returncode}: {run.stderr[:160]}")
        size=part.stat().st_size
        if size!=row["expected_bytes"]:
            raise ValueError(f"size mismatch downloaded {size} vs listed {row['expected_bytes']}")
        with part.open("rb") as f: magic=f.read(8)
        if ext==".pdf" and not magic.startswith(b"%PDF-"):
            raise ValueError("download is not a PDF")
        if ext == ".cbr" and not magic.startswith(b"Rar!\x1a\x07"):
            raise ValueError("download is not a RAR/CBR")
        if ext in (".zip",".cbz") and not magic.startswith(b"PK"):
            raise ValueError("download is not a ZIP/CBZ")
        sha=digest(part)
        part.rename(dest)
        output.update(status="downloaded_verified",actual_bytes=size,sha256=sha)
    except (OSError,ValueError,subprocess.TimeoutExpired) as e:
        output.update(error_type=type(e).__name__,error=str(e)[:220],partial_bytes=part.stat().st_size if part.exists() else 0)
    return output
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=pathlib.Path,required=True)
    ap.add_argument("--private-root",type=pathlib.Path,required=True)
    ap.add_argument("--ledger",type=pathlib.Path,required=True)
    ap.add_argument("--issue",action="append",help="publication:issue_id, repeat for bounded selections")
    ap.add_argument("--max-files",type=int,default=12)
    ap.add_argument("--max-total-mib",type=int,default=1024)
    ap.add_argument("--file-timeout",type=int,default=240)
    ap.add_argument("--execute",action="store_true",help="actually fetch public original scans")
    args=ap.parse_args(argv)
    try:
        rows=manifest_rows(args.manifest)
        if args.issue:
            wanted=set(args.issue)
            rows=[r for r in rows if f"{r['publication']}:{r['issue_id']}" in wanted]
            if len(rows)!=len(wanted):raise ValueError("some requested issue IDs not found")
        rows=rows[:args.max_files]
        if args.max_files<1 or args.max_files>32 or args.max_total_mib<1 or args.file_timeout<30:
            raise ValueError("invalid bounds")
        if sum(r["expected_bytes"] for r in rows)>args.max_total_mib*1024*1024:
            raise ValueError("declared total exceeds cap")
        if not args.execute:
            print(json.dumps({"status":"dry_run","files":len(rows),"declared_bytes":sum(x["expected_bytes"] for x in rows),
                              "issues":[f"{r['publication']}:{r['issue_id']}" for r in rows]},indent=2))
            return 0
        args.private_root.mkdir(parents=True,exist_ok=True)
        args.ledger.parent.mkdir(parents=True,exist_ok=True)
        if args.ledger.is_symlink():raise ValueError("ledger is symlink")
        for row in rows:
            result=acquire(row,args.private_root,args.file_timeout)
            with args.ledger.open("a",encoding="utf-8") as out:out.write(json.dumps(result,sort_keys=True)+"\n");out.flush();os.fsync(out.fileno())
            print(json.dumps({k:v for k,v in result.items() if k not in ("source_url","source_filename")}),flush=True)
        return 0
    except (ValueError,OSError,TypeError) as e:
        print("raw magazine collector failed: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":
    raise SystemExit(main())
