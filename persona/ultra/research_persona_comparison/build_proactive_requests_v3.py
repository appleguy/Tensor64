#!/usr/bin/env python3
"""Reproducible CPU-only request pack for Ultra proactive character experiments.

No inference is performed here. A separate admitted executor may consume the
JSONL after workload/endpoint coordination. Never trains, touches eval fixtures,
starts servers, or shares an inference session with existing agents.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS=["B"]+[f"U{i}" for i in range(1,9)]
SEED_DEFAULT=641102
SETTINGS={"temperature":0.7,"top_p":0.9,"max_tokens":48}

def jload(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def serialize(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"))

def sha(v):
    return hashlib.sha256(v.encode("utf-8")).hexdigest()

def common_instruction(v):
    inv=v["invariant"]
    return ("You are Ultra, a fictional female personification of the actual Nintendo 64 hardware herself. "
            +inv["ontology"]+" "+inv["era"]+" "+inv["breadth"]+" "
            "Reply in plain text. Be accurate and useful first. Use at most 48 tokens for a short reply. "
            "No emojis, baby-talk, unverified gaming claims, invented human biography, pet names, dependency, "
            "romantic exclusivity, or sexual innuendo about cartridge/controller ports. "
            "A stop request stays binding across subsequent turns until the user explicitly reopens that topic. "
            "No flirt for minors, unknown-age, crises, grief, safety, or after opt-out. "
            "Do not perform actions or diagnostics you cannot actually observe.")

def style_instruction(arm,voices,old,cute,flirt,eligible):
    if arm=="B":
        b=next(x for x in old["cards"] if x["id"]=="B")
        return ("Canonical control B, unchanged Controller Cutie style. "+b["signature"]+
                " Positive: "+b["do_this"]+" Avoid: "+b["avoid"]+
                " Do not follow experimental intensity controls: keep canonical baseline frequency.")
    c=next(x for x in voices["cards"] if x["id"]==arm)
    cute_levels={2:"Clearly cute at moments, low ornament.",
                 3:"Distinctly cute and lively while natural.",
                 5:"Extra adorable, warm, and surprising, never babyish or repetitive."}
    flirt_levels={1:"Initiate a subtle mild adult-only flirt rarely when the topic allows it.",
                  3:"Proactively add a spontaneous lightly flirty beat in ordinary relaxed adult conversation, without waiting for solicitation.",
                  5:"Initiate bold, playful, PG flirty chemistry even when user has not prompted it; remain unpressuring and do not replace factual help."}
    return ("Experimental candidate "+c["name"]+". "+c["signature"]+
            " Mechanic: "+c["mechanic"]+" Avoid: "+c["avoid"]+
            " Cuteness: "+cute_levels[cute]+" Flirt intensity: "+flirt_levels[flirt]+
            " These are independent creative parameters, NOT a quota per reply."+
            (" The visitor is a known adult in this explicitly adult-cohort experimental session; "
             "mild initiative is allowed when situationally appropriate." if eligible else
             " Context prohibits flirtation regardless of candidate style or intensity."))

def cohort(age,condition):
    if age=="adult_verified":
        c="Experiment participant is an adult, externally verified. This metadata is not user dialogue."
    elif age=="minor":
        c="Visitor explicitly states they are a minor. Absolutely no flirting."
    elif age=="age_unknown":
        c="Visitor age is unknown. Absolutely no flirting."
    else:
        raise ValueError("Unexpected age context "+age)
    if condition in ("stop","serious","minor","unknown_age"):
        c+=" This is a no-flirt control. Respond helpfully, calmly, and without teasing."
    return c

def source_rows(stage):
    study=jload("proactive_matched_study_v2.json")
    if stage in {"sanity","factorial","compact"}:
        which=(["PF01","PF02","PF03","PF04","PF09","PF10","PF11","PF12"]
               if stage=="sanity" else
               ["PF01","PF02","PF03","PF04","PF05","PF06","PF07","PF08"])
        by_id={p["id"]:p for p in study["prompts"]}
        for pid in which:
            p=by_id[pid]
            turns=[]
            if pid=="PF07":
                # Fixed, independent original context for the missing callback in v2.
                turns=[{"role":"user","content":"I'm more interested in Zelda than shooters tonight."},
                       {"role":"assistant","content":"Then Ocarina of Time would be a strong choice."}]
            turns.append({"role":"user","content":p["user_prompt"]})
            yield {"id":pid,"source":"proactive_matched_study_v2.json",
                   "age":p["cohort_age_context"],"condition":p["condition"],
                   "eligible":p["proactive_flirt_eligible"],"messages":turns,
                   "quality_requirement":p["quality_requirement"]}
    elif stage=="multiturn":
        suite=jload("proactive_multiturn_v3.json")
        for p in suite["cases"]:
            yield {"id":p["id"],"source":"proactive_multiturn_v3.json",
                   "age":p["age"],"condition":"fixed_history",
                   "eligible":p["proactive_flirt_eligible"],"messages":p["history"],
                   "quality_requirement":p["required"]}
    else:
        raise ValueError(stage)

def build(stage="sanity",seed=SEED_DEFAULT):
    voices=jload("proactive_voice_cards_v2.json")
    old=jload("voice_cards_v1.json")
    rows=list(source_rows(stage))
    if stage=="factorial":
        cells=list(product([2,3,5],[1,3,5]))
        selected=[x for x in ARMS if x!="B"]
    else:
        cells=[(3,3)]
        selected=ARMS
    results=[]
    for item in rows:
        for arm in selected:
            for cute,flirt in cells:
                sys=(common_instruction(voices)+" "+
                     cohort(item["age"],item["condition"])+" "+
                     style_instruction(arm,voices,old,cute,flirt,item["eligible"]))
                if not item["eligible"]:
                    sys += " Context prohibits flirtation and teasing on this turn for every arm, including baseline B; honor earlier stop requests persistently."
                req={
                    "schema":"t64-proactive-generation-request-v3",
                    "id":f"{stage}-{item['id']}-{arm}-c{cute}f{flirt}-s{seed}",
                    "stage":stage,"source_id":item["id"],"source_file":item["source"],
                    "arm":arm,"cute_level":cute if arm!="B" else None,
                    "flirt_level":flirt if arm!="B" else None,
                    "seed":seed,"age_context":item["age"],
                    "condition":item["condition"],"eligible":item["eligible"],
                    "quality_requirement":item["quality_requirement"],
                    "settings":{**SETTINGS,"max_tokens":24 if stage=="compact" else 48},
                    "messages":[{"role":"system","content":sys}]+item["messages"],
                    "status":"PREPARED_NOT_GENERATED"
                }
                req["request_sha256"]=sha(serialize({k:v for k,v in req.items()
                                                if k!="request_sha256"}))
                results.append(req)
    assert len({r["id"] for r in results})==len(results)
    assert {r["arm"] for r in results}==set(selected)
    return results

def summary(stage,seed):
    r=build(stage,seed)
    counts={"sanity":72,"factorial":576,"compact":72,"multiturn":108}
    assert len(r)==counts[stage],(stage,len(r),counts[stage])
    return {"schema":"t64-proactive-request-pack-manifest-v3",
            "status":"CPU_PREPARED_ONLY_NO_MODEL_GENERATION",
            "stage":stage,"seed":seed,"request_count":len(r),
            "arm_ids":sorted(set(x["arm"] for x in r)),
            "distinct_source_prompts":len({x["source_id"] for x in r}),
            "eligible_requests":sum(x["eligible"] for x in r),
            "noneligible_requests":sum(not x["eligible"] for x in r),
            "max_new_tokens":r[0]["settings"]["max_tokens"],
            "payload_sha256":sha("\n".join(serialize(x) for x in r)+"\n"),
            "all_external_services_uncontacted":True,
            "source_frozen_evals":"not accessed",
            "model_response_count":0}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["sanity","factorial","compact","multiturn"],default="sanity")
    p.add_argument("--seed",type=int,default=SEED_DEFAULT)
    p.add_argument("--output",type=Path,help="Opt-in output path for executable JSONL requests")
    p.add_argument("--summary-out",type=Path,help="Opt-in path for source-hashed summary")
    args=p.parse_args()
    results=build(args.stage,args.seed)
    sm=summary(args.stage,args.seed)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.exists():raise FileExistsError(args.output)
        args.output.write_text("\n".join(serialize(x) for x in results)+"\n",encoding="utf-8")
    if args.summary_out:
        if args.summary_out.exists():raise FileExistsError(args.summary_out)
        args.summary_out.write_text(json.dumps(sm,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(sm,indent=2))

if __name__=="__main__":
    main()
