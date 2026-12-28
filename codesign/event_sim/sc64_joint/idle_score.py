"""Score the cost of shortening the guest idle pause at the same activation gates."""
import argparse
import json
from pathlib import Path

from .activation_score import check_trace, observe
from .activation import ISOLATED, cases
from .idle_spacing import job, DELAYS
from .ledger import check, stem
from .ledger_score import ERRORS, load
from .projection_control import demand


def compare(source,changed,baseline,trial):
    check((source.early_period,source.fragments,source.descriptors,source.reference) ==
          (changed.early_period,changed.fragments,changed.descriptors,changed.reference),
          "different guest or byte layout")
    check(trial["posts"][:2]==baseline["posts"][:2] and
          trial["idle"][0]==baseline["idle"][0] and
          trial["sd"][:source.early]==baseline["sd"][:source.early] and
          [p for p in trial["pi"] if p["rank"]==4]==[p for p in baseline["pi"] if p["rank"]==4],
          "earlier service changed")
    for before,after in zip(source.actions,changed.actions,strict=True):
        if before[0]==2 and before[4]>source.early:
            check(before[:2]==after[:2] and before[3:]==after[3:] and
                  before[2]-after[2]==source.period[1]-changed.period[1],"changed required work")
        else:
            check(before==after,"changed non-idle action")
    for kind,keys in (("pi",("index","rank","cart","source","size","ack","need")),
                      ("sd",("n","cart","lba","sectors","slot")),
                      ("posts",("tail","first"))):
        check(all(all(x[k]==y[k] for k in keys)
                  for x,y in zip(baseline[kind],trial[kind],strict=True)),
              "changed PI or SD transaction")


def measure(layer,record,native,origin,gates):
    budget=demand(record,layer)
    data=record["end"]
    rows=observe(record,layer,native,origin,gates)
    # A wait group may contain a gate or calibration cost which is mandatory.
    # Evaluate the blocked interval from the first legal poll point to release.
    groups=[]
    for g in record["idle"][1:]:
        need=layer.actions[g["action"]][4]
        sd=record["sd"][need-1]
        start=g["start"]+g["required"]
        end=g["end"]
        pending=max(0,sd["head"]-start)
        check(start<=end and sd["visible"]<=end,"unobserved blocking job")
        groups.append(dict(action=g["action"],need=need,reads=g["iterations"],start=start,end=end,
                           head=sd["head"],pending=pending,after=end-start-pending))
    check(sum(x["pending"]+x["after"] for x in groups)==budget["wait"],
          "wait partition does not close")
    reads=[p for p in record["reads"] if p["action"]>record["posts"][1]["action"] and
           p["kind"] in (2,4)]
    check(len(reads)==budget["idle_reads"]+budget["catchup_reads"],"wrong demand sample count")
    head=layer.early
    repeats=0
    for sample in record["reads"]:
        if sample["action"]>record["posts"][1]["action"]:
            repeats+=int(sample["seen"]==head)
            head=sample["seen"]
    check(head==len(record["sd"]),"last demand HEAD was not sampled")
    result=dict(**budget,joined=data["joined"]-record["posts"][0]["end"],
                repeated=repeats,repeated_over_512=max(0,repeats-512),
                last_head=data["head"],last_observed=data["visible"],polls=data["polls"],
                early_reads=record["idle"][0]["iterations"],fifo=data["minimum"],
                gate_reads=len(gates),hits=sum(x["carried"] for x in rows),
                exact_values=sum(x["seen"]==x["predicted"] for x in rows if x["checked"]),
                wire_reads=sum(x["returned"]-x["start"] for x in reads),
                demand_samples=sum(x["end"]-x["start"] for x in reads),
                intervals=len(groups),pending=sum(g["pending"] for g in groups),
                after=sum(g["after"] for g in groups))
    return dict(groups=groups,metrics=result,gates=[x for x in rows if x["checked"]])


def score(root,build,control):
    base=json.loads((control/"events.json").read_text())["observed"]
    folder=root/"early/folded/slots/prep/carry/activation/isolated"
    traces={tag:json.loads((folder/f"trace-a12-{tag}.json").read_text()) for tag in ISOLATED}
    raw,layers,totals,metrics={},{},{},{}
    # Within a layer the isolated arms must render exactly the unmodified
    # serial or checked fixture. Only then can the same pin log be reused.
    for tag,i,name,source,native,origin in cases(root,ISOLATED):
        check(name in ("hot611","probe611"),"isolated layer requires a new pin run")
        gates=check_trace(native,source,origin,traces[tag],tag)
        ref=base[f"{name}_{i:02}"]
        for us in DELAYS:
            key=f"{tag}_{us}"
            args=job(build,name,source,us)
            layer=args[2]
            fixture=stem(*args[1:])
            if us==50:
                data=ref
            else:
                check((build/(fixture+".layer")).read_text()==layer.render(),"stimulus changed")
                if fixture not in raw:
                    raw[fixture]=load(*args)
                data=raw[fixture]
            compare(source,layer,ref,data)
            entry=layers.setdefault(key,{})[i]=measure(layer,data,native,origin,gates)
            result=entry["metrics"]
            entry["fixture"]=fixture if us!=50 else f"{name}_{i:02}"
            result["saved"]=ref["end"]["joined"]-data["end"]["joined"]
            result["extra_reads"]=data["end"]["polls"]-ref["end"]["polls"]
            check(result["saved"]==layers[tag+"_50"][i]["metrics"]["total"]-result["total"],
                  "change outside demand")
            if tag!="hot611":
                result["gate_gain"]=layers[f"hot611_{us}"][i]["metrics"]["joined"]-result["joined"]
    for us in DELAYS:
        for i in range(12):
            q4,q6,both=(layers[f"{tag}_{us}"][i]["metrics"]
                        for tag in ("probe4only611","probe6only611","probe611"))
            check(q4["gate_gain"]+q6["gate_gain"]==both["gate_gain"] and
                  q4["gate_reads"]+q6["gate_reads"]==both["gate_reads"],
                  "isolated gate arms do not recombine")
    for key,group in layers.items():
        rows=[x["metrics"] for x in group.values()]
        total=totals[key]={k:sum(r[k] for r in rows) for k in rows[0]}
        total["fifo"]=min(r["fifo"] for r in rows)
        total["max_polls"]=max(r["polls"] for r in rows)
        total["max_repeats"]=max(r["repeated"] for r in rows)
        total["past_512"]=sum(r["repeated"]>512 for r in rows)
        total["faster"]=sum(r["saved"]>0 for r in rows)
        total["slower"]=sum(r["saved"]<0 for r in rows)
        total["worst"]=min(r["saved"] for r in rows)
        total["best"]=max(r["saved"] for r in rows)
        total["marginal_ticks"]=total["saved"]/max(1,total["extra_reads"])
        metrics.update({key+"_"+k:v for k,v in total.items()})
    for k in ("jobs","requests","visits","wrap","words","posts","stops",*ERRORS):
        metrics[k]=sum(d["end"][k] for d in raw.values())
    metrics.update(new_cases=len(raw),calendars=sum(map(len,layers.values())))
    return dict(observed=raw),dict(metrics=metrics,totals=totals,layers=layers)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","control","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    raw,summary=score(args.root.resolve(),args.build.resolve(),args.control)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
