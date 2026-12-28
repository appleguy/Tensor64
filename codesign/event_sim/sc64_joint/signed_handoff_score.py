"""Price an uninterrupted signed first readout and A12 step through its final PI join."""
import argparse
import json
from pathlib import Path

from .budget_frame_score import layer_score
from .frame_score import layer_bus
from .landing_frame_score import claims
from .ledger import check,ticks
from .ledger_score import ERRORS
from .replay_score import records
from .run import read_log
from .signed_handoff import bind,files,program,schedules,DONORS,MODES
from .state_edges import terminal
from .strips import N,SECTOR
from .strips_score import readout,groups


def pin_edges(data):
    """Validate raw DAT/DMA edges even with the optional recorder disarmed."""
    pins=iter(data["pins"])
    previous=0
    for x in data["sd"]:
        dat,dma,fall=terminal(x)
        state=0
        for value,t in ((2,None),(3,None),*fall):
            edge=next(pins)
            check((edge["before"],edge["value"])==(state,value) and
                  previous<edge["tick"] and (t is None or t==edge["tick"]),
                  "inconsistent DMA or DAT state")
            previous,state=edge["tick"],value
        check(state==0 and previous==max(dat,dma)<x["head"] and
              x["commit"]<x["head"]<=x["visible"],"early visible release")
        x.update(idle=previous,late_commit=int(x["commit"]>previous))
    check(next(pins,None) is None,"extra SD activity")


def probes(data,native):
    """Test the row-busy branch at the scheduled sample, before the status cost."""
    info=[]
    actual=[p for p in data["pi"] if p["rank"]<4]
    parts=native["pi"]
    for i,(p,op) in enumerate(zip(actual,parts,strict=True)):
        check((p["rank"],p["source"],p["size"],p["ack"])==
              (op["rank"],op["file_byte_offset"],op["size"],op["ack"]),
              "changed expert read")
        if "probe" not in op:
            continue
        start,end=(p["issue"]+ticks(t)-ticks(op["issue"]) for t in op["probe"])
        clear=p["end"]<=start
        low=parts[i+1]["overlap"]=="row_low"
        check(clear==op["probe_idle"]==low and p["launch"]<start<end<=p["joined"],
              "row PI status would change the scheduled branch")
        result=dict(rank=p["rank"],band=op["band"],clear=clear,start=start,end=end,
                    margin=start-p["end"],high=p["index"],high_ack=p["ack"])
        if low:
            q=actual[i+1]
            check(q["issue"]==p["joined"] and q["rank"]==p["rank"] and
                  (q["offset"],q["offset"]+q["size"])==(p["ack"],p["offset"])
                  and q["ack"]==p["offset"]+p["size"] and q["cart"]+q["size"]==p["cart"],
                  "row PI piece or contiguous ACK lost")
            result.update(low=q["index"],low_ack=q["ack"])
        info.append(result)
    return info


def consume(series,head,bus,windows):
    """Prove every inherited PI byte was written by the corresponding fill."""
    size=N*SECTOR
    by_key={tuple(k):i for i,k in enumerate(series.plan["keys"])}
    used=[]
    for b,w in zip(bus,windows,strict=True):
        layer=w.layer.number
        for rank,key in enumerate(w.native["service_keys"]):
            if (layer,key) not in by_key:
                continue
            ordinal=by_key[layer,key]
            posted=head["sd"][ordinal]
            base=posted["cart"]
            parts=[p for p in b["pi"] if p["rank"]==rank and p["offset"]<size]
            pos=0
            for p in sorted(parts,key=lambda q:q["offset"]):
                check((p["offset"],p["source"],p["cart"],p["prefix"])==
                      (pos,posted["lba"]*SECTOR+pos,base+pos,1) and
                      head["start"]["origin"]+posted["visible"]<=b["start"]["origin"]+p["issue"],
                      "filled source, destination or visibility changed")
                pos+=p["size"]
            check(pos==size and parts[-1]["ack"]==size and len(parts) in (2,3) and
                  (len(parts)==3)==(base%131072+size>131072),"incomplete filled page")
            used.append(dict(layer=layer,rank=rank,key=key,n=ordinal,source=posted["lba"],
                             base=base,slot=posted["slot"],pieces=[p["index"] for p in parts],
                             first=b["start"]["origin"]+parts[0]["issue"],bytes=pos))
    check(len(used)==len({p["n"] for p in used}),"page reused unexpectedly")
    return used


def compare_payload(bus,windows):
    """Honor service reordering while requiring identical per-key data."""
    payload=[]
    for b,w in zip(bus,windows,strict=True):
        for rank,key in enumerate(w.native["service_keys"]):
            pos=0
            chunks=sorted((p["offset"],p["size"],p["source"]) for p in b["pi"] if p["rank"]==rank)
            for off,n,source in chunks:
                check(off==pos and source==chunks[0][2]+off,"gap in expert image")
                pos+=n
            check(pos==w.layer.bundle,"incomplete expert")
            payload.append((w.layer.number,key,chunks[0][2],pos))
        payload.extend((w.layer.number,-1,p["cart"],p["size"]) for p in b["pi"] if p["rank"]==4)
    return sorted(payload)


def timeline(text,series,windows,tr,*,marked=False):
    """Use one clock from the first signed PI through the last joined byte."""
    prefix,*sections=text.split("FOPEN,")
    head,metrics=readout(prefix,series)
    head["groups"]=groups(series,head)
    pin_edges(head)
    boundary,=records(prefix,"FHANDOFF","at jobs cmds slot".split())
    its=head["start"]["origin"]
    now=its+head["end"]["elapsed"]
    original=series.plan["start"]
    n=len(series.pages)
    check(boundary==dict(at=now,jobs=n,cmds=original%64+2*n,slot=(original+n)%64)
          and not head["verify"] and not head["words"],"handoff paid time or changed ring")
    bus,rows=[],[]
    for section,w in zip(sections,windows,strict=True):
        b=layer_bus("FOPEN,"+section,w,now,handoff=original,marked=marked)
        pin_edges(b)
        row=layer_score(b,w,tr)
        row.update(probes=probes(b,w.native),reserved=claims(b,w),seams=b["seams"],
                   service=w.native["service_keys"],start=now-its,
                   finish=b["close"]["end"]-its,cursor=w.layer.cursor)
        bus.append(b)
        rows.append(row)
        now=b["close"]["end"]
    return head,metrics,bus,rows


def check_case(text,series,tr,windows):
    check(text.splitlines().count("HANDOFF_OK")==text.splitlines().count("FRAME_OK")==1 and
          not any(x in text for x in ("FAIL","%Error","MODEL fifo overflow","TRSTATUS,","TRWORD,")),
          "missing or recorded handoff")
    head,clock,bus,rows=timeline(text,series,windows,tr)
    stats={k:sum(r["metrics"][k] for r in rows) for k in rows[0]["metrics"]}
    final,=records(text,"FRETURN","at jobs cmds slot".split())
    n=len(series.pages)
    ring=series.plan["start"]
    count=n+stats["jobs"]
    check(final==dict(at=bus[-1]["close"]["end"],jobs=count,cmds=ring%64+2*count,
                      slot=(ring+count)%64),"different ring, command count or incomplete frame")
    used=consume(series,head,bus,windows)
    checks=[p for r in rows for p in r["probes"]]
    reads=[p for r in rows for p in r["reserved"]]
    all_sd=head["sd"]+[p for b in bus for p in b["sd"]]
    early=head["end"]["elapsed"]
    elapsed=final["at"]-head["start"]["origin"]
    until=int(tr["layers"][-1]["expert"]+windows[-1].native["pi"][-1]["joined"])
    planned=ticks(until)
    seam=[p for r in rows for p in r["seams"]]
    short=[p for r in rows for p in r["short"]]
    check(elapsed-early==stats["prepost"]+stats["publication"]+stats["joined"]+stats["quiet"]
          and count==len(all_sd) and not any(stats[k] for k in ERRORS) and
          stats["visits"]*16==stats["sd_bytes"] and count==final["jobs"] and
          all(x["slot"]==(ring+j)%64 for j,x in enumerate(all_sd)),
          "unpaid clock, malformed SD receipt or changed cursor")
    stats.update(elapsed=elapsed,readout=early,readout_jobs=n,
                 readout_margin=min((x["margin"] for x in head["groups"]),default=0),
                 readout_floor=clock["minimum"],readout_missed=clock["pi_miss"],
                 readout_slip=head["end"]["slip"],decode=elapsed-early,
                 planned_decode=planned,decode_drift=elapsed-early-planned,
                 planned=ticks(series.length)+planned,filled=len(used),
                 filled_bytes=sum(p["bytes"] for p in used),filled_seams=sum(len(p["pieces"])==3 for p in used),
                 filled_parts=sum(len(p["pieces"]) for p in used),minimum=min(r["minimum"] for r in rows),
                 row_checks=len(checks),row_hits=sum(x["clear"] for x in checks),
                 row_margin=min(x["margin"] for x in checks),reserved=len(reads),
                 miss_reserved=sum(r["slack"]<0 for r in reads),seams=len(seam),
                 separate_25=sum(x["first_alone"] for x in seam),
                 second_lead_25=min((x["signed_slack"] for x in seam),default=0),
                 early_ack_81=sum(x["first_join"]<x["second_seen"] for x in short),
                 sd_total=count,sd_sectors=sum(x["sectors"] for x in all_sd),
                 commits_after_idle=sum(x["late_commit"] for x in all_sd),
                 first_cursor=ring,decode_cursor=ring+n,final_cursor=ring+count,
                 final_slot=final["slot"],total_wrap=sum(x["slot"]==63 for x in all_sd))
    return dict(metrics=stats,layers=rows,used=used),dict(head=head,bus=bus,final=final)


def pair(current,ref):
    m=current["metrics"]
    p=ref["metrics"]
    delta={k:m[k]-p[k] for k in m}
    check(delta["pi_bytes"]==delta["body_bytes"]==0 and
          delta["elapsed"]==delta["readout"]+delta["decode"] and
          delta["sd_sectors"]==N*m["readout_jobs"]+delta["early_sectors"]+delta["demand_sectors"],
          "unmatched payload or clocks")
    rows=[]
    for a,b in zip(current["layers"],ref["layers"],strict=True):
        check(a["layer"]==b["layer"] and a["keys"]==b["keys"],"changed guest selection")
        changes={k:a["metrics"][k]-b["metrics"][k] for k in a["metrics"]}
        elapsed=(a["finish"]-a["start"])-(b["finish"]-b["start"])
        check(elapsed==sum(changes[k] for k in ("prepost","publication","joined","quiet")),
              "unattributed layer time")
        rows.append(dict(layer=a["layer"],elapsed=elapsed,order=int(a["service"]!=b["service"]),
                         cumulative=a["finish"]-b["finish"],changes=changes))
    check(rows[-1]["cumulative"]==delta["elapsed"],"wrong endpoint")
    return dict(delta=delta,layers=rows)


def score(root,build):
    observed,results,paired,metrics={},{},{},{}
    initial=image=None
    for d,m,series,tr,layers in schedules(root):
        windows=bind(series,tr,layers,d)
        strips,frame,log=files(build,d,m)
        check(strips.read_text()==series.render() and frame.read_text()==program(series,windows),
              "different input")
        item,actual=check_case(read_log(log,"HANDOFF_OK"),series,tr,windows)
        data=compare_payload(actual["bus"],windows)
        lines=frame.read_text().splitlines()
        _,cold,hot,_=map(int,lines[0].split())
        seeded=lines[cold+1:cold+1+hot]
        if initial is None:
            initial,image=seeded,data
        check(initial==seeded and image==data,"changed initial data or requested image")
        key=d+"_"+m
        results[key]=item
        observed[key]=actual
        for k in ("readout","decode","elapsed","planned","sd_total","sd_sectors","filled",
                  "filled_parts","readout_margin","row_margin","minimum","final_cursor","seams",
                  "repaid","early_ack_81","readout_missed","commits_after_idle"):
            metrics[key+"_"+k]=item["metrics"][k]
    for d in DONORS:
        entry=pair(results[d+"_all"],results[d+"_phase"])
        paired[d]=entry
        for k in ("readout","decode","elapsed","planned","decode_drift","early_wait","demand",
                  "sd_sectors","requests","jobs","demand_sectors","early_sectors"):
            metrics[d+"_delta_"+k]=entry["delta"][k]
    all_metrics=[r["metrics"] for r in results.values()]
    for k in ("sd_total","row_checks","row_hits","checks","hits","requests","filled_parts",
              "miss_reserved","catchup",*ERRORS):
        metrics[k]=sum(m[k] for m in all_metrics)
    metrics.update(cases=len(results),layers=sum(len(r["layers"]) for r in results.values()),
                   initial_regions=len(initial),minimum=min(m["minimum"] for m in all_metrics),
                   row_margin=min(m["row_margin"] for m in all_metrics))
    check(metrics["cases"]==len(DONORS)*len(MODES),"missing paired schedule")
    return observed,dict(metrics=metrics,results=results,paired=paired)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("root","build","out"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    raw,summary=score(args.root.resolve(),args.build.resolve())
    args.out.mkdir(parents=True,exist_ok=True)
    for k,data in (("events",raw),("summary",summary)):
        with (args.out/(k+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
