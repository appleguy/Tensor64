#!/usr/bin/env python3
"""Produce private, reproducible diagnostic-only cleaned text from classic books.

The source must be a pinned locally downloaded Gutenberg .txt file.
Unmodified source remains in raw/. Cleaned text, paragraph hashes and
content metadata stay OUT of public Git; report only aggregate counts and
source SHA in repo. Detects START/END markers, never treats metadata as prose.
No inference about final AI training rights from Gutenberg accessibility.
"""
from __future__ import annotations

import argparse,hashlib,json,re
from pathlib import Path

START=re.compile(r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",re.I|re.M)
END=re.compile(r"^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",re.I|re.M)
PARAGRAPH_SPLIT=re.compile(r"\n\s*\n+")


def clean(raw:str)->str:
    start=START.search(raw);end=END.search(raw)
    if not start or not end or end.start()<=start.end():
        raise ValueError("Gutenberg START/END markers missing or invalid")
    story=raw[start.end():end.start()]
    # Preserve text content but remove excess whitespace/header boilerplate.
    paragraphs=[]
    for p in PARAGRAPH_SPLIT.split(story):
        clean_p=re.sub(r"[ \t]+"," ",p.strip())
        clean_p="\n".join(line.strip() for line in clean_p.splitlines() if line.strip())
        if clean_p:
            paragraphs.append(clean_p)
    if len(paragraphs)<50:
        raise ValueError("implausibly short book")
    return "\n\n".join(paragraphs)+"\n"


def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--report",type=Path)
    args=ap.parse_args()
    try:
        if args.output.exists():
            raise ValueError("destination exists, refusing to overwrite")
        args.output.mkdir(parents=True)
        meta=[]
        for p in sorted(args.root.glob("pg*.txt")):
            if p.is_symlink() or p.stat().st_size>2_000_000:
                raise ValueError("symlink or unexpected book size")
            raw=p.read_bytes();extracted=clean(raw.decode("utf-8-sig"))
            dest=args.output/p.name
            with dest.open("x",encoding="utf-8") as f:f.write(extracted)
            meta.append({"title_id":p.stem,"raw_sha256":hashlib.sha256(raw).hexdigest(),
                "clean_sha256":hashlib.sha256(extracted.encode()).hexdigest(),
                "raw_bytes":len(raw),"clean_utf8_bytes":len(extracted.encode()),
                "paragraphs":len(PARAGRAPH_SPLIT.split(extracted))})
        if not meta:raise ValueError("no book files found")
        report={"schema_version":"t64-pd-literature-diagnostic-v1","source":"Project Gutenberg historic public-domain originals",
            "books":meta,"total_clean_utf8_bytes":sum(r["clean_utf8_bytes"] for r in meta),
            "training_rights_certified":False,
            "notice":"Diagnostic only. US public-domain status and Project Gutenberg distribution conditions require individual review before any public model training or redistribution."}
        data=json.dumps(report,indent=2,sort_keys=True)+"\n"
        if args.report:
            with args.report.open("x") as f:f.write(data)
        print(json.dumps({"books":len(meta),"clean_utf8_bytes":report["total_clean_utf8_bytes"],
                          "rights":"diagnostic_only; not training approved"}))
        return 0
    except (OSError,ValueError,UnicodeError) as exc:
        print("book cleaner error: "+str(exc),file=__import__("sys").stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
