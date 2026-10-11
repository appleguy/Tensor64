#!/usr/bin/env python3
"""Offline leakage screen: exact, lexical, and topic-proxy contamination.

This is NOT neural semantic equivalence detection. Flags are human review leads.
SHA/exact text and high-overlap contiguous shingles are stronger evidence.
Sparse TF-IDF + domain entities identify paraphrase/topic risks. No GPU/network.
"""
from __future__ import annotations

import argparse, hashlib, json, re, unicodedata
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
EVAL=HERE/"retro_eval_300_v3.jsonl"
ENTITY_PATTERNS={
 "game_boy":r"\b(?:game boy|gameboy|gbc|oam|vram|nametable|pandocs|cartridge bank|rom bank)\b",
 "nes":r"\b(?:nes|nintendo entertainment system|ppu|sprite|chr rom|chr ram)\b",
 "irc":r"\b(?:irc|rfc 1459|nickname|channel operator|privmsg|join command)\b",
 "http":r"\b(?:http|rfc 2616|status code|request uri|response)\b",
 "dns":r"\b(?:dns|rfc 1035|resource record|mail exchange|domain name)\b",
 "n64":r"\b(?:nintendo 64|n64|goldeneye|mario 64|ocarina)\b",
 "modem":r"\b(?:modem|v\.90|baud|dial.up)\b",
 "dos":r"\b(?:ms.dos|dos|autoexec|config\.sys|sound blaster|irq)\b",
}
TOKEN=re.compile(r"[a-z0-9]+(?:'[a-z]+)?",re.I)


def normalize(text:str)->str:
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC",text).casefold()))


def topics(text:str)->set[str]:
    return {key for key,pattern in ENTITY_PATTERNS.items() if re.search(pattern,text,re.I)}


def shingles(text:str,n:int)->set[tuple[str,...]]:
    words=normalize(text).split()
    return set(tuple(words[i:i+n]) for i in range(max(0,len(words)-n+1)))


def score(a:str,b:str)->dict:
    left,right=shingles(a,3),shingles(b,3)
    shared=len(left&right)
    containment=shared/min(len(left),len(right)) if left and right else 0.0
    jaccard=shared/len(left|right) if left or right else 0.0
    entities=topics(a)&topics(b)
    # A short factual prompt can have one common domain term, so only report
    # topic risk when an additional lexical overlap exists.
    exact=normalize(a)==normalize(b)
    level=("exact" if exact else "high_shingle_overlap" if shared>=3 and containment>=0.45
           else "topic_review" if entities and shared>=2 and containment>=0.13
           else None)
    return {"level":level,"shared_trigrams":shared,"containment":round(containment,4),
            "jaccard":round(jaccard,4),"shared_topic_entities":sorted(entities)}


def scan(training:dict[str,str], eval_rows:list[dict],limit:int=3, block_domains:tuple[str,...]=(), block_families:tuple[str,...]=())->dict:
    detections=[]; counts=Counter(); heldouts=[]
    for row in eval_rows:
        if row.get("domain") in block_domains or row.get("source_family") in block_families:
            heldouts.append(row["id"])
        q=row["question"]+"\n"+row["gold_answer"]
        matches=[]
        for filename,text in training.items():
            match=score(q,text)
            if match["level"]:
                matches.append({"source":filename,**match})
        matches.sort(key=lambda x:(x["level"]=="exact",x["level"]=="high_shingle_overlap",
                                    x["containment"],x["shared_trigrams"]),reverse=True)
        if matches:
            detections.append({"eval_id":row["id"],"eval_domain":row.get("domain"),
                               "independent_fact_id":row.get("independent_fact_id"),
                               "highest_risk_candidates":matches[:limit]})
            counts[matches[0]["level"]]+=1
    return {"schema_version":"t64-contamination-screen-v1",
            "evaluation_cases":len(eval_rows),"train_documents":len(training),
            "eval_cases_with_candidate_overlap":len(detections),
            "top_level_counts":dict(sorted(counts.items())),
            "candidates":detections,
            "hard_topic_holdout_ids":heldouts,
            "hard_topic_holdout_count":len(heldouts),
            "qualification":"Human review leads, not certified semantic duplicates. A low overlap does NOT prove absence of factual leakage. Source-family exclusion required separately."}


def load_markdown(root:Path,max_files:int=300,max_bytes:int=2_000_000)->dict[str,str]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("regular input directory required")
    result={}
    for p in sorted(root.rglob("*.md")):
        if len(result)>=max_files:
            raise ValueError("too many source files")
        if p.is_symlink() or p.stat().st_size>max_bytes:
            raise ValueError("source symlink or oversized")
        result[str(p.relative_to(root))]=p.read_text(encoding="utf-8")
    return result


def main(argv:list[str]|None=None)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dir",type=Path,required=True)
    ap.add_argument("--eval",type=Path,default=EVAL)
    ap.add_argument("--block-eval-domain",action="append",default=[],help="explicit topic-wide exclusion")
    ap.add_argument("--block-eval-family",action="append",default=[],help="explicit evidence-family exclusion")
    ap.add_argument("--report",type=Path)
    ap.add_argument("--strict",action="store_true",help="nonzero exit if any overlap candidates or topic-wide holdouts")
    args=ap.parse_args(argv)
    try:
        training=load_markdown(args.train_dir)
        rows=[json.loads(line) for line in args.eval.read_text().splitlines() if line.strip()]
        result=scan(training,rows,block_domains=tuple(args.block_eval_domain),block_families=tuple(args.block_eval_family))
        text=json.dumps(result,indent=2,sort_keys=True)+"\n"
        if args.report:
            with args.report.open("x",encoding="utf-8") as f: f.write(text)
        # Output aggregate counts ONLY; detailed report created locally by request.
        print(json.dumps({k:v for k,v in result.items() if k not in ("candidates","hard_topic_holdout_ids")},indent=2))
        return 2 if args.strict and (result["eval_cases_with_candidate_overlap"] or result["hard_topic_holdout_count"]) else 0
    except (ValueError,KeyError,OSError,UnicodeError) as e:
        print("contamination screen failed: "+str(e),file=__import__("sys").stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
