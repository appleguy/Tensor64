"""Time the last observed HEAD and every PI deadline in a live signed readout."""
import argparse
import json
from pathlib import Path

from .frame_score import status, WORD
from .ledger import check, ticks
from .ledger_score import READ
from .replay_score import records
from .run import read_log
from .state_edges import explain, decode_states
from .strips import programs, files, SECTOR, N


def verify_pages(series,returns,end,final):
    pieces=iter(returns)
    moment=end["elapsed"]
    minimum=99
    seams=0
    for i,(cart,source,_) in enumerate(series.pages):
        offset=0
        while offset<N*SECTOR:
            p=next(pieces)
            addr=cart+offset
            n=min(N*SECTOR-offset,131072-addr%131072)
            check((p["index"],p["offset"],p["cart"],p["length"])==(i,offset,addr,n)
                  and moment<=p["start"]<p["end"] and p["floor"]>0,
                  "wrong verification piece, order or page")
            p["source"]=source*SECTOR+offset
            moment=p["end"]
            minimum=min(minimum,p["floor"])
            offset+=n
            seams+=int(offset<N*SECTOR)
    check(next(pieces,None) is None and final==dict(readback=N*SECTOR*len(series.pages),
          pieces=len(returns),seams=seams,floor=minimum,slot=series.plan["cursor"]%64,
          stops=len(series.pages)),"extra read or changed ring on readback")


def timing(series,rows):
    pi=rows["pi"]
    calls=[iter(rows[k]) for k in ("posts","polls","pi")]
    observed=slip=last=0
    for index,(kind,i,start,end,size) in enumerate(series.calendar):
        event=next(calls[kind])
        check(event["start"]==start+slip>=last and event["end"]>event["start"],
              "unpaid time or overlapping pin activity")
        if kind==0:
            check(i==observed==event["first"] and size==event["jobs"]
                  and event["slot"]==(series.plan["start"]+i)%64 and
                  event["group"]==i//8,"different publication")
        elif kind==1:
            check(event["action"]==index and event["seen"]==event["tail"]==size
                  and i==observed and event["kind"]==1
                  and event["start"]<event["returned"]<=event["end"],"pending read at boundary")
            observed+=size
        else:
            check(event["index"]==i and event["observed"]==observed and
                  (event["cart"],event["length"])==series.reads[i] and size==event["length"]
                  and event["start"]<event["first"]<event["end"] and event["floor"]>0,
                  "signed PI changed")
            event.update(wire=event["end"]-event["start"],slack=end+slip-event["end"])
        last=event["end"]
        event["overrun"]=max(0,last-end-slip)
        slip+=event["overrun"]
    done=rows["end"]
    check(all(next(it,None) is None for it in calls) and
          len(pi)==done["reads"]==308 and done["bytes"]==sum(p["length"] for p in pi)==20160000
          and done["slip"]==slip and done["elapsed"]==ticks(series.length)+slip>=last,
          "wrong elapsed or missing PI")
    return dict(cold_overrun=pi[0]["overrun"],
                post_overrun=sum(p["overrun"] for p in rows["posts"]),
                minimum=min(p["floor"] for p in pi),first_wire=pi[0]["wire"],
                min_slack=min(p["slack"] for p in pi[1:]),
                pi_miss=sum(p["slack"]<0 for p in pi[1:]),
                pi_late=sum(p["overrun"] for p in pi[1:]),wire=sum(p["wire"] for p in pi))


def groups(series,rows):
    sd=rows["sd"]
    previous=0
    for i,(x,(a,s,price)) in enumerate(zip(sd,series.pages,strict=True)):
        check((x["n"],x["cart"],x["lba"],x["slot"])==(i,a,s,(series.plan["start"]+i)%64)
              and previous<x["rx_first"]<=x["first"]<x["rx"]<=x["ack"]<=x["commit"]
              <x["head"]<=x["visible"],"bad SD write, HEAD or slot")
        previous=x["head"]
        x.update(sectors=N,price=price)
    end=rows["end"]
    n=len(sd)
    check(end["sent"]==end["observed"]==end["stops"]==n
          and end["commands"]==2*n and end["groups"]==end["polls"]==len(rows["posts"])
          and not end["paused"] and end["visits"]==n*3552,"missing independent command or bad visits")
    inspected=[]
    for post,sample,planned in zip(rows["posts"],rows["polls"],series.plan["groups"],strict=True):
        j=post["first"]
        group=sd[j:j+post["jobs"]]
        head=group[-1]["head"]
        span=head-post["end"]
        check(group[0]["rx_first"]>=post["end"] and all(x["visible"]==sample["end"] for x in group)
              and sample["start"]<=sample["returned"]<=sample["end"] and head<=sample["returned"],
              "not observed at planned read")
        inspected.append(dict(first=series.plan["start"]+j,jobs=len(group),slot=post["slot"],
             full=planned["full_head"],wrap=int(post["slot"]+len(group)>64),
             posted=post["end"],head=head,observed=sample["end"],span=span,
             margin=sample["start"]-head,reported=sample["returned"]-head,
             delta=span-ticks(planned["end"]-planned["posted"])))
    check(sum(x["wrap"] for x in inspected)==series.plan["wraps"],"wrong number of wrapped writes")
    return inspected


def service(series,rows):
    inspected=groups(series,rows)
    n=len(series.pages)
    live=dict(sd=rows["sd"],pins=rows["pins"],end=dict(joins=0,jobs=n,stops=rows["end"]["stops"]))
    edges=explain([live],rows["words"],live=True)
    phases=[p["tick"]-t for p,(_,t,_) in zip(rows["pins"],decode_states(rows["words"]),strict=True)]
    skew=max(phases)-min(phases) if phases else 0
    check(skew<=31,"elapsed timestamps drifted")
    rows.update(groups=inspected,edges=edges)
    for p in rows["pi"]:
        p["joint"]=sum(max(0,min(p["end"],g["head"])-max(p["start"],g["posted"]))
                       for g in inspected)
    return dict(min_margin=min((g["margin"] for g in inspected),default=0),skew=skew,
                wraps=sum(g["wrap"] for g in inspected),
                joint=sum(x["joint"] for x in rows["pi"]),
                joint_calls=sum(bool(x["joint"]) for x in rows["pi"]),
                expired=sum(g["margin"]<0 for g in inspected),
                commit_late=sum(e["after_idle"] for e in edges),
                max_lag=max((e["commit_lag"] for e in edges),default=0),
                min_joint=min((p["floor"] for p in rows["pi"] if p["joint"]),default=0))


def readout(text,series):
    start,=records(text,"SSTART","origin phase jobs budget checks".split())
    end,=records(text,"SDONE",("elapsed slip groups sent observed reads bytes visits under "
                               "polls paused refresh commands stops").split())
    rows=dict(start=start,end=end,
         posts=records(text,"SPOST","group first jobs slot start end".split()),
         polls=records(text,"LREAD",READ),
         pi=records(text,"SPIECE","index cart length start first end floor observed".split()),
         sd=records(text,"SSD","n slot cart lba rx_first first rx ack commit head visible".split()),
         pins=records(text,"FPIN",("tick","before","value")),
         verify=records(text,"SVERIFY","index offset cart length start end floor".split()),
         words=records(text,"TRWORD",WORD))
    check((start["phase"],start["jobs"],start["budget"],start["checks"])==
          (series.plan["start"]%64,len(series.pages),ticks(series.length),series.plan["terms"]["checks"]),
          "wrong start")
    return rows,timing(series,rows)


def analyze(text,series):
    check(text.splitlines().count("STRIPS_OK")==1 and not any(
          x in text for x in ("FAIL","%Error","MODEL fifo overflow")),"bad simulation")
    rows,time=readout(text,series)
    end=rows["end"]
    finish,=records(text,"SFINAL","readback pieces seams floor slot stops".split())
    close,=records(text,"TRSTATUS",("mode","status"))
    rows.update(finish=finish,close=close)
    screening=status("release",dict(close,count=len(rows["words"])),rows["words"])
    check(not screening["full"] and screening["dat"]==screening["dma"]==len(series.pages)
          and [w["value"] for w in rows["words"] if w["kind"]==4]==[0,0x6201,0x6202],
          "short capture")
    info=service(series,rows)
    verify_pages(series,rows["verify"],end,finish)
    return rows,dict(**end,**time,**info,records=screening["events"],verified=finish["readback"],
                    verification_pieces=finish["pieces"],seams=finish["seams"],finish=finish["slot"],
                    count=series.plan["count"])


def score(root,build):
    data=programs(root)
    observed,groups,totals={},{},{}
    for key,series in data.items():
        inp,log=files(build,key)
        check(inp.read_text()==series.render(),"changed source")
        item,m=analyze(read_log(log,"STRIPS_OK"),series)
        groups[key]=m
        observed[key]=item
        m["extra"]=m["elapsed"]-groups["phase"]["elapsed"]
        m["residual"]=m["extra"]-ticks(m["count"])
        for r,p in zip(item["pi"],observed["phase"]["pi"],strict=True):
            check((r["cart"],r["length"])==(p["cart"],p["length"]),"different control")
            r["wire_delta"]=r["wire"]-p["wire"]
        m["max_abs_wire_delta"]=max(abs(x["wire_delta"]) for x in item["pi"])
        for k in ("extra","residual","minimum","min_margin","min_slack","verified","seams",
                  "commit_late","wire","pi_miss","max_abs_wire_delta"):
            totals[key+"_"+k]=m[k]
    for k in ("reads","bytes","sent","commands","groups","visits","wraps","under","commit_late",
              "verified","verification_pieces","seams","expired","pi_miss","records","joint_calls"):
        totals[k]=sum(x[k] for x in groups.values())
    totals.update(scenarios=len(observed),minimum=min(m["minimum"] for m in groups.values()),
                  min_margin=min(m["min_margin"] for m in groups.values() if m["groups"]),
                  min_slack=min(m["min_slack"] for m in groups.values()))
    return observed,dict(metrics=totals,results=groups)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","build","out"):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    raw,summary=score(args.root.resolve(),args.build.resolve())
    args.out.mkdir(parents=True,exist_ok=True)
    for k,x in (("events",raw),("summary",summary)):
        with (args.out/(k+".json")).open("x") as f:
            json.dump(x,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
