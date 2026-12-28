"""Compare matched V6 rotary and reader calendars with identical signed readout."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import fmean

from .v6_early_score import contrast
from .v6_resource_score import read, MS


POLICY = "probe4only611"
DONORS = ("resident1","resident6")
ARMS = ("prior","r","h","s","t")
NUMERIC = ("early_MB","demand_MB","sd_MB","unused_MB","pi_MB","commands","pieces",
           "early_wait_ms","expert_ms","exposed_ms","idle_ms")


def parts(wall):
    return dict(rotary=wall["rope_and_kv"], reader=sum(wall[k] for k in ("qk","softmax","av")),
                pi_wait=wall["pi_exposed"], early_wait=wall.get("early_wait",0))


def differences(old, new):
    """Separate the net calendar change from overlapping intervals."""
    result={k:old[k]-new[k] for k in old}
    result["displaced_ms"]=-result["early_wait"]-result["pi_wait"]
    result["gross_ms"]=result["rotary"]+result["reader"]
    result["net_ms"]=result["gross_ms"]-result["displaced_ms"]
    return result


def check_turns(rows):
    for t in rows:
        if (t["generated"] != 1+t["steps"]
                or abs(t["turn_ms"]-t["prefill_ms"]-t["decode_ms"])>1e-5):
            raise ValueError("unclosed turn or repeated first prediction")


def score(root, prior, judgments):
    paths={"prior":prior,**{k:root/k for k in ARMS[1:]}}
    scores={k:read(p/"signed/score.json") for k,p in paths.items()}
    primary=scores["t"]
    if any(v["heads"]!=primary["heads"] for v in scores.values()):
        raise ValueError("different readout plans")
    results,metrics={},{}
    def add(name,d):
        metrics.update({name+"_"+k:v for k,v in d.items()})
    for reader in ("body","a12"):
        labels=judgments["v6-"+reader]["cases"]
        grade=primary["results"][reader]["grade"]
        out=results[reader]=dict(grade=grade,donors={})
        policy={k:read(p/(reader+".json.gz"))["policies"][POLICY] for k,p in paths.items()}
        for donor in DONORS:
            tag=f"{reader}_{donor}"
            key=f"retain38/{donor}/signed-d"
            info=out["donors"][donor]=dict(arms={},contrasts={})
            traces={}
            current=primary["results"][reader]["donors"][donor]
            ref=current["arms"]["strips"]["turns"]
            check_turns(ref)
            for mode,source in scores.items():
                a=source["results"][reader]
                if a["grade"]!=grade:
                    raise ValueError("grading changed on a calibration replay")
                name="strips" if source["policy"]==POLICY else POLICY
                arm=a["donors"][donor]["arms"][name]
                check_turns(arm["turns"])
                decode=policy[mode][donor]
                d=decode["decoded"]
                if d["projection"].get("kv_clock",{}).get("mode","prior")!=mode:
                    raise ValueError("mismatched clock")
                raw=d["results"][key]
                fields=d["fields"]
                if fields[:4]!=["id","step","live","count"]:
                    raise ValueError("wrong decode ledger")
                entries=raw["rows"]
                if sum(t["steps"] for t in ref)!=len(entries):
                    raise ValueError("position count")
                traces[mode]=entries
                q=arm["summary"]
                if abs(sum(x[3] for x in entries)/MS/len(entries)-sum(raw["wall_ms"].values()))>1e-5:
                    raise ValueError("resource clock does not close")
                info["arms"][mode]=dict(summary=q,parts=parts(raw["wall_ms"]))
                add(tag+"_"+mode,q)
                add(tag+"_"+mode,parts(raw["wall_ms"]))
                if mode=="t":
                    info["arms"][mode]["issue_sensitivity_ms"]={
                        k:raw["policies_ms"]["hybrid"]-raw["policies_ms"][k]
                        for k in ("third","fourth","ordinary","one","blocking")}
                    add(tag+"_issue",info["arms"][mode]["issue_sensitivity_ms"])
                    continue
                report=contrast(arm["turns"],ref,labels)
                info["contrasts"][mode]=report
                add(tag+"_vs_"+mode,report["summary"])
            for before,after in (("prior","r"),("r","h"),("h","s"),("s","t"),("r","t"),("prior","t")):
                a,b=info["arms"][before],info["arms"][after]
                delta=differences(a["parts"],b["parts"])
                rows=list(zip(traces[before],traces[after],strict=True))
                if any(x[:3]!=y[:3] or x[-2:]!=y[-2:] for x,y in rows):
                    raise ValueError("changed positions or expert timing")
                net=fmean((x[3]-y[3])/MS for x,y in rows)
                if abs(net-delta["net_ms"])>1e-5 or abs(net-a["summary"]["step_ms"]+b["summary"]["step_ms"])>1e-5:
                    raise ValueError(("unexplained calendar difference",before,after,net,delta))
                delta.update(first_ms=1000*(a["summary"]["first_s"]-b["summary"]["first_s"]),
                             request_ms=1000*(a["summary"]["mean_s"]-b["summary"]["mean_s"]),
                             steps_won=sum(x[3]>y[3] for x,y in rows), steps_lost=sum(x[3]<y[3] for x,y in rows))
                name=before+"_to_"+after
                info.setdefault("deltas",{})[name]=delta
                add(tag+"_"+name,delta)
            for control in ("probe611","fixed"):
                info["contrasts"][control]=current["contrasts"][control]
                add(tag+"_vs_"+control,current["contrasts"][control]["summary"])
            summary=read(root/"t/score.json")["arms"][reader]["results"][donor][POLICY]
            info["witness_wait_ms"]=summary["waits"]
            info["traffic"]={k:summary["summary"][k] for k in NUMERIC}
            add(tag+"_traffic",info["traffic"])
            print(reader,donor,info["arms"]["t"]["summary"],flush=True)
    return dict(evidence="SIM-CONDITIONAL",policy=POLICY,units="ms except explicit units",
                sources={mode:str(p) for mode,p in paths.items()},results=results,metrics=metrics)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    for key in ("root","prior","controls"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    result=score(args.root,args.prior,read(args.controls)["models"])
    (args.root/"score.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.127
