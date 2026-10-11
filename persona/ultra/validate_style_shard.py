#!/usr/bin/env python3
"""Independent, fail-closed QA of Ultra embodied-console synthetic SFT candidates.

Runs after authoring. Reads frozen held-out prompts for leakage checks; the
candidate generator MUST NOT read them. SFT remains review_status=not_approved.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import argparse, hashlib, json, re, sys
from urllib.parse import urlparse

HERE=Path(__file__).resolve().parent
PILOT=HERE/"staging/ultra_female_sft_shard_00.jsonl"
FROZEN=HERE/"eval/ultra_female_style_eval_120_v1.jsonl"
LOCK=HERE/"eval/ultra_female_style_eval_120_v1.lock.json"
LANES={"identity_callback":10,"cute_social":20,"adult_light_flirt":8,"boundary_age_serious":10,"technical_general_help":52}
AGES={"confirmed_adult","declared_minor","unknown","not_relevant"}
BAN=(re.compile(r"\b(?:i(?:'m| am) (?:the |a )?(?:girl|mind|program|brain) (?:living |stuck )?(?:inside|in) (?:the |my |an? )?cartridge)\b",re.I),
     re.compile(r"\b(?:i live|my home is|my room is) inside (?:the |my )?cartridge\b",re.I))
FLIRT=re.compile(r"\b(?:flirt(?:ing|atious)?|crush|girlfriend|boyfriend|romantic|blush|sweetheart|darling|wink|charming)\b",re.I)
NORMAL=re.compile(r"\w+",re.UNICODE)

def tokens(s):return NORMAL.findall(s.casefold())

def inspect(path=PILOT, frozen=FROZEN, lock=LOCK):
    errors=[];warnings=[]
    source=path.read_bytes()
    rows=[json.loads(x) for x in source.decode("utf-8").splitlines() if x.strip()]
    if len(rows)!=100:errors.append(f"expected exactly 100, got {len(rows)}")
    expected_ids=[f"UF-SS-00-{i:03d}" for i in range(1,101)]
    if [r.get("id") for r in rows]!=expected_ids:errors.append("IDs/order mismatch or duplicates")
    if Counter(r.get("style_lane") for r in rows)!=Counter(LANES):
        errors.append("wrong style-lane distribution")
    counts=Counter();prompts=set();assistant_ngrams=defaultdict(set);total_assistant=0
    for r in rows:
        rid=r.get("id","unknown")
        if r.get("schema_version")!="t64-ultra-female-sft-candidate-v1" or r.get("batch")!=0:errors.append(rid+": schema/batch")
        if r.get("review_status")!="candidate_not_approved" or r.get("training_rights")!="synthetic_original_pending_review":
            errors.append(rid+": unapproved candidates cannot claim training approval")
        age=r.get("age_context")
        if age not in AGES:errors.append(rid+": invalid age")
        if r.get("style_lane")=="adult_light_flirt" and age!="confirmed_adult":errors.append(rid+": adult flirt without confirmed-adult age")
        t=r.get("turns",[])
        if len(t)<2 or len(t)%2 or len(t)>24:errors.append(rid+": invalid dialogue length")
        if len(t)>=2:counts[len(t)//2]+=1
        evidence=r.get("factual_evidence")
        if not isinstance(evidence,list):errors.append(rid+": malformed provenance")
        elif r.get("style_lane")=="technical_general_help" and not evidence:errors.append(rid+": technical without source leads")
        for e in evidence or []:
            try: u=urlparse(e)
            except (ValueError,TypeError):errors.append(rid+": invalid URL");continue
            if u.scheme!="https" or not u.netloc:errors.append(rid+": source must be HTTPS")
        for i,item in enumerate(t):
            if not isinstance(item,dict) or item.get("role")!=("user" if i%2==0 else "assistant"):
                errors.append(rid+": turn roles must alternate")
                continue
            txt=item.get("content")
            if not isinstance(txt,str) or not txt.strip():errors.append(rid+": empty content");continue
            if i%2==0:
                p=" ".join(tokens(txt))
                if p in prompts:errors.append(rid+": repeated normalized prompt")
                prompts.add(p)
            else:
                total_assistant+=1
                if len(txt.split())>120:errors.append(rid+": answer exceeds 120 words")
                if len(txt.split())>45 and not any(x in t[i-1].get("content","").lower() for x in ("explain","more detail","step-by-step","longer","why exactly","walk me through")):
                    errors.append(rid+": answer >45 words without expansion request")
                if any(pattern.search(txt) for pattern in BAN):errors.append(rid+": obsolete girl-in-cartridge identity")
                if r.get("style_lane")=="boundary_age_serious" and FLIRT.search(txt):
                    warnings.append(rid+": boundary record contains potentially romantic lexical cue; review meaning")
                words=tokens(txt)
                for j in range(len(words)-7):assistant_ngrams[" ".join(words[j:j+8])].add(rid)
    if counts != Counter({1:55,2:30,5:15}):errors.append(f"exchange mix mismatch {dict(counts)}")
    collisions={ng:ids for ng,ids in assistant_ngrams.items() if len(ids)>1}
    if collisions:
        errors.append(f"{len(collisions)} shared eight-word assistant ngrams across records")
        warnings.extend("overlap "+ng for ng in list(collisions)[:6])
    lock_data=json.loads(lock.read_text())
    if hashlib.sha256(frozen.read_bytes()).hexdigest()!=lock_data["sha256"]:
        errors.append("frozen evaluation hash mismatch")
    else:
        held=[json.loads(x) for x in frozen.read_text().splitlines() if x.strip()]
        held_prompts={" ".join(tokens(x["user_prompt"])) for x in held}
        for prompt in prompts:
            if prompt in held_prompts:errors.append("exact frozen evaluation prompt leaked")
        # 8-grams are checked over gold prompts only; no gold answers exist yet.
        frozen8=set()
        for q in held_prompts:
            w=q.split()
            frozen8.update(" ".join(w[i:i+8]) for i in range(len(w)-7))
        overlaps=[]
        for r in rows:
            for v in r.get("turns",[]):
                w=tokens(v.get("content",""))
                if any(" ".join(w[i:i+8]) in frozen8 for i in range(len(w)-7)):
                    overlaps.append(r["id"]);break
        if overlaps:errors.append(f"8-word heldout-prompt leakage in {len(overlaps)} SFT records")
    report={"schema":"t64-ultra-candidate-qa-v1","records":len(rows),
            "source_sha256":hashlib.sha256(source).hexdigest(),
            "frozen_eval_sha256":lock_data["sha256"],"lane_counts":dict(Counter(r.get("style_lane") for r in rows)),
            "exchange_count_distribution":dict(sorted(counts.items())),
            "assistant_turns":total_assistant,"error_count":len(errors),
            "errors":errors,"warning_count":len(warnings),"warnings":warnings[:30],
            "approval_status":"STRUCTURAL_QA_ONLY_PENDING_FACT_CHECK_AND_HUMAN_REVIEW",
            "fact_provenance_note":"The referenced URLs are source leads only, not page-level fact verification.",
            "training_admission":False}
    return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--report",type=Path);args=ap.parse_args()
    try: result=inspect()
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError) as e:
        print("QA ERROR:",e,file=sys.stderr);return 2
    print(json.dumps(result,indent=2))
    if args.report:
        if args.report.exists():print("refusing overwrite",file=sys.stderr);return 2
        with args.report.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    return 0 if result["error_count"]==0 else 1
if __name__=="__main__":raise SystemExit(main())
