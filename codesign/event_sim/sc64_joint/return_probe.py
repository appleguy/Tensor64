"""Follow the Q4 gate branch when a repaired demand job changes a previous HEAD."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from .ledger import check, run_layer, ticks
from .ledger_score import load, ERRORS
from .return_retry import ORIGINAL, CURRENT, cases, describe
from .activation_score import observe


def activation(w,rank):
    gate,=[x for x in w.native["events"] if x["kind"]=="gate" and x["args"]==[rank]]
    first,=[x for x in w.native["pi"] if x["band"]==rank*28+16 and x["part"]==0]
    check(first["overlap"]=="activation" and first["size"]==18944,"need a Q4 carry")
    return gate["end"],first["issue"],first["required_head"]-w.layer.cursor


def transition(w):
    """Use a real gate → read_consume → sync transition on the same layer."""
    rank=3
    end,issue,need=activation(w,rank)
    read,=[x for x in w.native["events"] if x["kind"]=="read_gate" and end<=x["start"]<issue]
    g=w.gates[rank]
    check(read["clock"]=="read_consume" and read["required_head"]==w.layer.cursor+need and
          g["expected"]>=g["need"]==need,"missing measured gate lookup")
    return read["start"]-end, read["end"]-end, issue-end


def branch(w,template):
    """Replace only the host transition into the first activation launch.

    Keep the following nominal action widths in the original clock phase.
    The new condition is checked at the caller's read, before ld_require
    can add any emergency polls on the dependent PI request.
    """
    layer=w.layer
    gate,issue,need=activation(w,0)
    j,=[k for k,x in enumerate(layer.reference) if x[0]==w.origin+ticks(issue)]
    requested=layer.actions[j]
    check(0 not in w.gates and requested[0]==3 and requested[4]==need and
          layer.actions[j-1][0]==1 and 0<template[0]<template[1]<template[2],"wrong probe entry")
    start,stop,launch=(w.origin+ticks(gate+x) for x in template)
    gap=start-layer.reference[j-1][1]
    check(gap>=0 and requested[2]==w.origin+ticks(issue)-layer.reference[j-1][1],
          "intervening operation at gate")
    # Preserve the nominal subsequent timestamps for matching source events.
    # The actual cumulative wall follows the emitted delta actions.
    extra=launch-(w.origin+ticks(issue))
    check(extra>0 and stop<=w.origin+ticks(issue),"probe must have positive cost")
    sample=(1,0,gap,stop-start,0,0,0,0,0,0,0)
    changed=(*requested[:2],launch-stop,*requested[3:])
    actions=(*layer.actions[:j],sample,changed,*layer.actions[j+1:])
    refs=(*layer.reference[:j],(start,stop),*layer.reference[j:])
    other={r:dict(g,action=g["action"]+int(g["action"]>=j)) for r,g in w.gates.items()}
    other[0]=dict(action=j,need=need,expected=need,entry=start-w.origin-ticks(gate))
    return replace(w,layer=replace(layer,reference=refs,actions=actions),gates=other),j,extra


def trials(root,prior):
    history=json.loads((prior/"summary.json").read_text())["results"]
    template=None
    for tag,case,w,base,fault in cases(root):
        if tag!=CURRENT:
            continue
        i=w.layer.number
        if i==1 and fault is None:
            template=transition(w)
        key=f"{tag}_{i}_{case}"
        rec=history[key]
        if not rec["matched"]:
            check(fault is not None and rec["branch"]=="different prior-read activation decision",
                  "unresolved control or different gate")
            revised,j,fee=branch(w,template)
            yield key,"repair_recheck_"+case,revised,base,fault,j,fee


def measure(w,base,fault,j,fee,current,prior,clean):
    before=[x for x in prior["reads"] if x["action"]<j]
    check(before==[x for x in current["reads"] if x["action"]<j] and
          [p for p in prior["pi"] if p["action"]<j]==[p for p in current["pi"] if p["action"]<j]
          and current["retry"]==prior["retry"],"a different history before the branch")
    need=w.gates[0]["need"]
    last=before[-1]
    first,=[r for r in current["reads"] if r["action"]==j and r["kind"]==1]
    issued,=[p for p in current["pi"] if p["action"]==j+1]
    sd=current["sd"][need-1]
    check(last["action"]==j-1 and last["kind"]==1 and last["seen"]<need<=last["tail"]
          and first["seen"]>=need and first["end"]==sd["visible"]<=issued["issue"]
          and not any(j<=x["action"]<=j+1 and x["kind"]==4 for x in current["reads"]),
          "Q4 gate would not authorize this command")
    row=describe(w,current,clean,base,fault)
    decisions=observe(current,w.layer,w.native,w.origin,w.gates)
    check(decisions[0]["checked"] and decisions[0]["carried"] and row["matched"]==1,
          "unexpected later carry")
    row.update(previous_seen=last["seen"],required=need,probe_seen=first["seen"],
               sample=first["start"],probe_lead=first["start"]-sd["head"],
               probe_cost=fee,change=row["joined"]-prior["end"]["joined"],
               saved_catchup=prior["end"]["catchup"]-current["end"]["catchup"],
               decisions=decisions)
    return row


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","build","prior","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    build=args.build.resolve()
    tasks=list(trials(args.root.resolve(),args.prior))
    check(tasks,"no missed gate")
    if args.run:
        def driver(item):
            _,name,w,_,fault,*_=item
            return run_layer(build,name,w.layer,"off",fault=fault)
        with ThreadPoolExecutor(max_workers=2) as pool:
            check(all(list(pool.map(driver,tasks))),"invalid simulation")
    raw=json.loads((args.prior/"events.json").read_text())
    rows,events,pairs={},{},{}
    for key,name,w,base,fault,j,fee in tasks:
        data=events[key]=load(build,name,w.layer,"off",fault=fault)
        clean=raw[f"{CURRENT}_{w.layer.number}_control"]
        row=rows[key]=measure(w,base,fault,j,fee,data,raw[key],clean)
        control=key.replace(CURRENT,ORIGINAL)
        old=raw[control]
        old_clean=raw[f"{ORIGINAL}_{w.layer.number}_control"]
        check(row["source"]==old["sd"][old["retry"]["job"]]["lba"]+old["retry"]["sector"]
              and old["retry"]["reason"]==row["reason"],"unpaired fault")
        other=old["end"]["joined"]-old_clean["end"]["joined"]
        pairs[key]=dict(original=other,changed=row["delay"],delta=row["delay"]-other)
    metrics=dict(cases=len(rows),matched=sum(x["matched"] for x in rows.values()),
                 min_lead=min(x["probe_lead"] for x in rows.values()),
                 minimum=min(x["minimum"] for x in rows.values()),
                 dirty=sum(x["errors"] for x in rows.values()))
    for k in (*ERRORS,"words","jobs","posts","stops","requests"):
        metrics[k]=sum(x["end"][k] for x in events.values())
    for k,x in pairs.items():
        metrics[k+"_delay"]=x["changed"]
        metrics[k+"_delta"]=x["delta"]
    args.out.mkdir(parents=True,exist_ok=True)
    for k,x in (("events",events),("summary",dict(metrics=metrics,results=rows,comparison=pairs))):
        with (args.out/(k+".json")).open("x") as f:
            json.dump(x,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
