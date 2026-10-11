#!/usr/bin/env python3
"""Clean pinned CC0 Pan Docs Markdown into private, line-located text snapshots.

Output is newly created private directory. Emits only metadata aggregate JSON
to public artifacts, never original/cleaned text. Content may contain modern
discoveries; CC0 licensing alone does not establish Ultra's 2002 knowledge.
Does not automatically admit source families to model training.
"""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess
from pathlib import Path

def sha(blob:bytes)->str:
    return hashlib.sha256(blob).hexdigest()

def extract(text:str)->tuple[str,list[dict]]:
    paragraphs=[]
    buf=[];start=0;fenced=False
    def flush(line_num):
        nonlocal buf,start
        if buf:
            content=" ".join(buf).strip()
            if len(content)>=35:
                paragraphs.append({"line_start":start,"line_end":line_num-1,
                                   "sha256":sha(content.encode("utf-8")),"text":content})
            buf=[];start=0
    for line_num,line in enumerate(text.splitlines(),1):
        s=line.strip()
        if s.startswith(chr(96)*3) or s.startswith("~~~"):
            flush(line_num);fenced=not fenced;continue
        if fenced or s.startswith("{{#include") or s.startswith("<!--") or s.startswith("![]"):
            flush(line_num);continue
        if not s or s.startswith("#") or s.startswith("|") or s.startswith("<"):
            flush(line_num);continue
        s=re.sub(r"!\[[^\]]*\]\([^)]+\)","",s)
        s=re.sub(r"\[([^\]]+)\]\([^)]+\)",r"\1",s)
        s=re.sub(r"\[(.+?)\]\[(.+?)\]",r"\1",s)
        s=re.sub(r"\*\*|__","",s)
        s=re.sub(r"<[^>]*>","",s)
        s=re.sub(r"\s+"," ",s).strip()
        if not s:continue
        if not buf:start=line_num
        buf.append(s)
    flush(len(text.splitlines())+1)
    return "\n\n".join(p["text"] for p in paragraphs),paragraphs

def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkout",type=Path,required=True)
    ap.add_argument("--revision",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--report",type=Path)
    args=ap.parse_args()
    try:
        head=subprocess.check_output(["git","-C",str(args.checkout),"rev-parse","HEAD"],text=True).strip()
        if head != args.revision:
            raise ValueError("checkout revision mismatch")
        licensefile=(args.checkout/"LICENSE").read_text()
        if not licensefile.startswith("CC0 1.0 Universal"):
            raise ValueError("license proof missing")
        if args.output.exists():
            raise ValueError("output exists, refuse rewrite")
        args.output.mkdir(parents=True)
        sources=[];seen=set();duplicates=0
        for path in sorted((args.checkout/"src").rglob("*.md")):
            if path.is_symlink() or path.stat().st_size>500_000:
                raise ValueError("symlink or excessive Markdown")
            raw=path.read_bytes()
            clean,paragraphs=extract(raw.decode("utf-8"))
            if not clean:continue
            relative=path.relative_to(args.checkout/"src")
            dest=args.output/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.with_suffix(".txt").open("x") as f:f.write(clean+"\n")
            unique=0
            for p in paragraphs:
                if p["sha256"] in seen:duplicates+=1
                else:seen.add(p["sha256"]);unique+=1
            sources.append({"path":str(relative),"source_sha256":sha(raw),
                "text_sha256":sha((clean+"\n").encode()),"paragraphs":len(paragraphs),
                "unique_paragraphs":unique,"clean_bytes":len((clean+"\n").encode()),
                "original_bytes":len(raw),"temporal_admission":"review_required",
                "source_url":f"https://github.com/gbdev/pandocs/blob/{head}/src/{relative}",
                "paragraph_locators":[{"line_start":p["line_start"],"line_end":p["line_end"],
                                      "sha256":p["sha256"]} for p in paragraphs]})
        report={"schema_version":"t64-pandocs-extraction-v1","git_revision":head,
          "source_count":len(sources),"total_clean_utf8_bytes":sum(x["clean_bytes"] for x in sources),
          "total_paragraphs":sum(x["paragraphs"] for x in sources),
          "distinct_paragraph_hashes":len(seen),"duplicate_paragraphs":duplicates,
          "rights":"Pan Docs CC0-1.0, pending content-level provenance review",
          "training_ready":False,
          "evaluation_note":"Game Boy benchmark topics overlap Pan Docs. Do not promote to training without topic/entity holdouts.",
          "sources":sources}
        if args.report:
            with args.report.open("x") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
        print(json.dumps({key:report[key] for key in ("source_count","total_clean_utf8_bytes","total_paragraphs","distinct_paragraph_hashes","duplicate_paragraphs","training_ready")},indent=2))
        return 0
    except (ValueError,OSError,UnicodeError,subprocess.CalledProcessError) as exc:
        print("Pan Docs extraction error: "+str(exc),file=__import__("sys").stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
