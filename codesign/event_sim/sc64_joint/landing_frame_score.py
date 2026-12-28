"""Match full projection payloads and time W8 status against modeled PI completion."""
import json

from . import budget_frame as budget
from .budget_frame_score import frame
from .frame import files, render
from .frame_score import decode
from .landing_frame import PREFIX, POLICIES, programs
from .ledger import check
from .ledger_score import ERRORS
from .prep import e
from .run import read_log


def claims(data,window):
    """Keep scheduled W8 time separate from the modeled last data beat."""
    layer=window.layer
    n=layer.number
    post=data["posts"][0]
    body=[p for p in data["pi"] if p["rank"]==4]
    expected=[part for _,_,pieces in e.projection.parts(n) for part in pieces]
    check(sorted((p["cart"],p["size"]) for p in body)==sorted(expected) and
          all(p["ack"]==p["seen"]==p["need"]==0 and p["source"]==p["cart"] and
              (p["joined"]<=post["start"] or post["end"]<=p["issue"]) for p in body),
          "unpaid or overlapping projection")
    reserved=[]
    shift=0
    for j,(r,p) in enumerate(zip(window.native["reserved"],body[:post["action"]],strict=True)):
        op=layer.actions[j]
        a,b=layer.reference[j]
        check((p["action"],p["cart"],p["size"])==(j,r["addr"],r["size"]) and
              p["issue"]==a+shift and p["launch"]==p["issue"]+op[5] and
              p["joined"]==max(b+shift,p["end"]+op[6])<=post["start"],
              "reserved read before clear")
        slack=b+shift-op[6]-p["end"]
        residual=p["joined"]-(b+shift)
        check(residual==max(0,-slack),"unpriced landing slip")
        shift+=residual
        row=dict(layer=n,role=r["role"],cart=p["cart"],size=p["size"],issue=p["issue"],
                 launch=p["launch"],wire_end=p["end"],join=p["joined"],slack=slack,
                 spill=residual,check_at=b+shift-residual-op[6],first_list=post["start"],
                 floor=p["minimum"])
        if r["role"]=="u":
            low,=[x for x in body if x["cart"]==p["cart"]-26624 and x["size"]==26624]
            check(p["cart"]%131072==0 and post["end"]<=low["issue"]<low["joined"]
                  <=data["reads"][0]["start"],"wrong leading V0 owner")
            row.update(low_issue=low["issue"],low_join=low["joined"])
        reserved.append(row)
    check(post["start"]==layer.reference[post["action"]][0]+shift,"unpaid PI shift")
    return reserved


def measured(data,windows,close,words,tail,tr):
    result=frame(data,close,words,windows,tail,tr)
    totals=result["metrics"]
    booked=[]
    for b,w,item in zip(data,windows,result["layers"],strict=True):
        rows=claims(b,w)
        item.update(reserved=rows,projection_end=b["reads"][0]["start"]-b["posts"][0]["end"])
        booked.extend(rows)
    for tag in ("q0","q","u","v"):
        pieces=[r for r in booked if r["role"]==tag]
        totals[tag+"_count"]=len(pieces)
        totals[tag+"_min"]=min((r["slack"] for r in pieces),default=0)
        totals[tag+"_max"]=max((r["slack"] for r in pieces),default=0)
        totals[tag+"_bytes"]=sum(r["size"] for r in pieces)
        totals[tag+"_spill"]=sum(r["spill"] for r in pieces)
        totals[tag+"_wire"]=sum(r["wire_end"]-r["launch"] for r in pieces)
    totals.update(in_front=totals["quiet"]+totals["prepost"],
                  claimed=sum(r["size"] for r in booked),
                  spill=sum(r["spill"] for r in booked),
                  misses=sum(r["slack"]<0 for r in booked))
    check(totals["body_bytes"]==len(windows)*e.projection.LAYER and
          totals["step"]==totals["in_front"]+totals["publication"]+totals["first_read"]+
                          totals["early_wait"]+totals["gap"]+totals["demand"]+tail,
          "incomplete time or projection budget")
    return result


def comparable(entry,ref,bus,control):
    a,b=entry["metrics"],ref["metrics"]
    check(all(a[k]==b[k] for k in ("after","pi_bytes","requests","sd_bytes","cuts","repaid",
              "jobs","words","wrap","visits","posts","body_bytes","original","prep_count")),
          "different service envelope")
    for layer,other,r,t in zip(bus,control,entry["layers"],ref["layers"],strict=True):
        check(r["keys"]==t["keys"] and r["trimmed"]==t["trimmed"] and
              r["layer"]==t["layer"] and
              all(all(x[k]==y[k] for k in ("slot","lba","cart","sectors","price"))
                  for x,y in zip(layer["sd"],other["sd"],strict=True)),
              "changed rank, source or service price")
        def expert(x):
            return [tuple(p[k] for k in ("rank","cart","offset","size","source","need","ack"))
                    for p in x["pi"] if p["rank"]!=4]
        check(expert(layer)==expert(other),"different demand PI or ACK")
    entry["delta"]={k:v-b[k] for k,v in a.items()}


def score(root,build,donors,policies):
    check(policies[0]=="fit611","start with the matched original list")
    raw,groups,metrics={}, {}, {}
    for donor,tag,windows,after,tr in programs(root,donors,policies):
        key=donor+"_"+tag
        src,log=files(build,PREFIX+key,11)
        check(src.read_text()==render(windows,after),"different live calendar")
        bus,close,words=decode(read_log(log,"FRAME_OK"),11,windows,after)
        raw[key]=dict(bus=bus,close=close,words=words)
        item=groups[key]=measured(bus,windows,close,words,after,tr)
        ref=donor+"_fit611"
        comparable(item,groups[ref],bus,raw[ref]["bus"])
        for k in ("trace_events","early_miss","early_wait","claimed","misses","spill","step",
                  "q0_min","u_min","v_min","q_min","demand","minimum"):
            metrics[key+"_"+k]=item["metrics"][k]
        metrics[key+"_delta"]=item["delta"]["step"]
    runs=[x["metrics"] for x in groups.values()]
    metrics.update(frames=len(runs),layers=len(runs)*12,minimum=min(x["minimum"] for x in runs))
    for k in ("q0_count","u_count","v_count","q_count","spill","misses","jobs","words","visits",
              "posts","requests","wrap","stops","trace_events",*ERRORS):
        metrics[k]=sum(x[k] for x in runs)
    return raw,dict(metrics=metrics,results=groups)


def cli():
    args=budget.arguments(__doc__,reduce=True,policies=POLICIES)
    raw,summary=score(args.root.resolve(),args.build.resolve(),args.donors,args.policies)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,content in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(content,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
