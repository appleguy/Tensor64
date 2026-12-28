"""Compare exact fault sectors on the original and shortened A12 schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .activation_score import observe
from .budget_frame_score import short_boundary
from .landing_frame import programs
from .ledger import check, run_layer
from .ledger_score import load, ERRORS
from .repair import CRC, DATA
from .staged_score import boundary


ORIGINAL="probe4only611"
CURRENT="ringvalue611"


def fault_at(layer,base,offset,kind):
    hits=[(j,base+offset-s,kind) for j,(_,n,s,_) in enumerate(layer.descriptors)
          if s<=base+offset<s+n]
    check(len(hits)==1 and 111<=offset<775,"unique issued sector required")
    return hits[0]


def cases(root):
    for _,tag,windows,_,_ in programs(root,("resident1",),(ORIGINAL,CURRENT)):
        for i in (1,7):
            w=windows[i]
            layer=w.layer
            base,={(f[3]-f[5])//512 for f in layer.fragments if f[4]==0}
            length=25 if tag==ORIGINAL else 81
            check(layer.descriptors[8][1:3]==(length,base+636-length) and
                  layer.descriptors[9][1:3]==(139,base+636) and
                  (i!=7 or (layer.cursor+8)%64==63),"different first demand or wrap")
            yield tag,"control",w,base,None
            for offset in ((554,555,610,611,635,636) if i==1 else (635,636)):
                yield tag,f"crc{offset}",w,base,fault_at(layer,base,offset,CRC)
            if i==1:
                yield tag,"missing555",w,base,fault_at(layer,base,555,DATA)


def name(tag,case):
    return f"repair_return_{tag}_{case}"


def describe(w,entry,ref,base,fault):
    layer=w.layer
    check(all(all(p[k]==q[k] for k in ("source","ack","offset","need","size","cart","rank"))
              for p,q in zip(entry["pi"],ref["pi"],strict=True)) and
          all(all(p[k]==q[k] for k in ("lba","price","sectors","cart"))
              for p,q in zip(entry["sd"],ref["sd"],strict=True)),
          "changed recovered byte map")
    end=entry["end"]
    row=dict(layer=layer.number,base=base,joined=end["joined"],
             delay=end["joined"]-ref["end"]["joined"],minimum=end["minimum"],
             early=node_time(entry,layer)-node_time(ref,layer),
             first=entry["sd"][8]["visible"],second=entry["sd"][9]["visible"])
    if 0 in w.native["short_ranks"]:
        seam=short_boundary(entry,layer,0)
        row.update(ack1=seam["first_ack"],ack2=seam["second_ack"],
                   issue=seam["first_issue"],last_join=seam["second_join"])
    else:
        seam,=[s for s in boundary(entry,layer,"stage611") if s["rank"]==0]
        row.update(ack1=seam["high_ack"],ack2=seam["low_ack"],
                   issue=seam["high_issue"],last_join=seam["low_join"])
    check(row["ack1"]==312576 and row["ack2"]==340992,"incomplete band release")
    # A retry can alter whether the previously planned guest would choose a
    # carry. Keep a fixed-order payload test distinct from a matched branch.
    try:
        decisions=observe(entry,layer,w.native,w.origin,w.gates)
        row.update(matched=1,carried=sum(d["carried"] for d in decisions))
    except ValueError as exc:
        if fault is None or str(exc) not in (
            "changed gate outcome","different prior-read activation decision"):
            raise
        row.update(matched=0,branch=str(exc))
    if fault:
        retry=entry["retry"]
        j,sector,kind=fault
        sd=entry["sd"][j]
        check(sd["slot"]==0 and sd["posted"]==retry["reposted"] and
              retry["reposted"]<=sd["rx_first"]<=sd["commit"]<sd["head"]<=sd["visible"]
              and all(x["head"]<=retry["drain"] for x in entry["sd"][:j]) and
              all(p["need"]<=j or p["issue"]>=sd["visible"] for p in entry["pi"]),
              "unretired sector reached a reader")
        row.update(retry,offset=sd["lba"]+sector-base,source=sd["lba"]+sector,
                   sectors=sd["sectors"],retry_head=sd["head"],retry_seen=sd["visible"],
                   actual_visits=end["visits"]+retry["written"]//16)
    return row


def node_time(data,layer):
    return data["sd"][layer.early-1]["visible"]


def score(root,build):
    observed,rows,totals,pairs={}, {}, {}, {}
    for tag,case,w,base,fault in cases(root):
        i=w.layer.number
        key=f"{tag}_{i}_{case}"
        data=load(build,name(tag,case),w.layer,"off",fault=fault)
        observed[key]=data
        if fault is None:
            ref=data
        r=rows[key]=describe(w,data,ref,base,fault)
        if tag==CURRENT and fault:
            old=rows[f"{ORIGINAL}_{i}_{case}"]
            check((r["source"],r["reason"])==(old["source"],old["reason"]),"unpaired fault")
            label=f"L{i}_{case}"
            pairs[label]=dict(source=r["source"],previous=old["sectors"],now=r["sectors"],
                              old_delay=old["delay"],new_delay=r["delay"],
                              delta=r["delay"]-old["delay"],matched=min(r["matched"],old["matched"]))
            totals[label+"_ticks"]=pairs[label]["delta"]
    allrows=list(rows.values())
    totals.update(cases=len(rows),recovered=sum("kept" in x for x in allrows),
                  crc=sum(x.get("reason")==CRC for x in allrows),
                  unmatched=sum(not x["matched"] for x in allrows),
                  dirty=sum(x.get("errors",0) for x in allrows),
                  retry_bytes=sum(x.get("written",0) for x in allrows),
                  minimum=min(x["minimum"] for x in allrows))
    for k in ("words","visits","wrap","stops","jobs","requests","posts",*ERRORS):
        totals[k]=sum(data["end"][k] for data in observed.values())
    totals["all_visits"]=totals["visits"]+totals["retry_bytes"]//16
    return observed,dict(metrics=totals,results=rows,comparison=pairs)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for name_arg in ("root","build","out"):
        p.add_argument(name_arg,type=Path)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    root,build=args.root.resolve(),args.build.resolve()
    if args.run:
        tasks=[(build,name(tag,case),w.layer,"off",fault)
               for tag,case,w,_,fault in cases(root)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok=list(pool.map(lambda job:run_layer(*job[:4],fault=job[4]),tasks))
        check(all(ok),"bad one-shot trial")
    events,summary=score(root,build)
    args.out.mkdir(parents=True,exist_ok=True)
    for k,x in (("events",events),("summary",summary)):
        with (args.out/(k+".json")).open("x") as f:
            json.dump(x,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
