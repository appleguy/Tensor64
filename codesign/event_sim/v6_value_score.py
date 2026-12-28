"""Compare prompt-only FP32 V schedules against a single immutable decode tape.

The temperature or route policy of the saved host model never enters the
cost selector. Price every attempt to its final sampled decision.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from statistics import fmean

from .v6_packet_turn import charge, judged, totals, DONORS
from .v6_resource_score import read, bind, MS
from .v6_stream_price import PINS


def panel(control, trials, decode, price, grades, policy):
    runs=dict(previous=control,**trials)
    metrics,details={},{}
    for batch in ("32","full"):
        for donor in DONORS:
            key=f"retain38/{donor}/signed-d"
            dec=decode["policies"][policy][donor]["decoded"]
            if dec["reader"]!="body" or dec["projection"]["value"]!="t":
                raise ValueError("ordered FP32 V required")
            prefix=batch+"_"+donor
            per_run=details[prefix]={}
            for label,pf in runs.items():
                if (not pf["advance"] or not pf["last_only"] or
                        (label!="previous" and pf["prompt_value"]["rom"]!=PINS["v6-value-multi"])):
                    raise ValueError("incompatible prefill")
                calls=pf["turns"][batch][donor]
                turns=charge(bind(pf,dec,key,batch=batch),calls,
                             price["results"]["body"][donor][batch]["dual"]["turns"])
                result=totals(turns,grades)
                stats=Counter()
                costs=Counter()
                for t in turns:
                    raw=calls[t["id"]]["staged"]
                    c=raw["counters"]
                    if label!="previous" and (c.get("v_pairs",0)*2+c.get("v_singles",0)!=48*t["prompt"]
                            or c["attn8_calls"]!=48*t["prompt"]):
                        raise ValueError("omitted or duplicated V calls")
                    stats.update(c)
                    costs.update(raw["wall"])
                ref={t["id"]:t for t in per_run.get("previous",{}).get("turns",turns)}
                saved=[]
                for t in turns:
                    t0=ref[t["id"]]
                    if any(t[k]!=t0[k] for k in ("prompt","generated","steps","reason","decode_ms","admission_ms")):
                        raise ValueError("unexpected history, admission or later charge")
                    saved.append(t0["turn_ms"]-t["turn_ms"])
                m=dict(turns=len(turns),mean_s=result["suite_s"]/len(turns),
                       first_s=fmean(t["prefill_ms"] for t in turns)/1000,
                       steps=sum(t["steps"] for t in turns),step_ms=result["step_ms"],
                       saved_ms=fmean(saved),min_saved_ms=min(saved),max_saved_ms=max(saved),
                       wins=sum(x>0 for x in saved),data_s=result["seconds_per_complete"]["data"],
                       engram_s=result["seconds_per_complete"]["engram"],
                       allocation=pf["memory"][batch].get("value_colors",{}).get("bytes",0),
                       **{k:stats[k] for k in ("pi_bytes","sd_bytes","attn8_calls","v_pairs",
                             "v_singles","v_scatter_bytes","v_paired","pi_reads")},
                       **{k+"_ms":costs[k]/MS/len(turns) for k in ("v_scatter","attn8","pi_exposed","pi_host")})
                if label!="previous":
                    for k in ("pi_bytes","sd_bytes","attn8_calls","pi_reads"):
                        if m[k]!=per_run["previous"]["summary"][k]:
                            raise ValueError("projection traffic changed")
                per_run[label]=dict(summary=m,turns=turns,policy=pf.get("prompt_value"))
                metrics.update({prefix+"_"+label+"_"+k:v for k,v in m.items()})
            serial=per_run["s"]["turns"]
            together=per_run["m"]["turns"]
            ds=[a["turn_ms"]-b["turn_ms"] for a,b in zip(serial,together,strict=True)]
            metrics.update({prefix+"_paired_ms":fmean(ds),prefix+"_paired_low_ms":min(ds),
                            prefix+"_paired_high_ms":max(ds),prefix+"_paired_wins":sum(x>0 for x in ds)})
    return dict(evidence="SIM-CONDITIONAL",policy=policy,grade=grades,results=details,metrics=metrics)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--decode",type=Path,required=True)
    ap.add_argument("--policy",default="aligned-fused")
    ap.add_argument("--control",type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve()
    grades=judged(root.parents[4]/"broad64-20261227/v8-projection","body")
    price=read(root/"prefill/retain/packet/dual/price.json")
    runs={case:read(args.folder/(case+".json.gz")) for case in ("s","m","direct")}
    result=panel(read(args.control),runs,read(args.decode),price,grades,args.policy)
    (args.folder/"score.json").write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    for key,record in result["results"].items():
        print(key,*(round(r["summary"]["first_s"],5) for r in record.values()))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.82
