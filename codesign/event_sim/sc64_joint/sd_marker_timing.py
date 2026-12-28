"""Characterize whether short terminal states could disappear behind a PI marker."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .ledger import check
from .state_edges import terminal


def aperture(trials):
    """Use the fixture's measured loss pattern, separately for each falling order."""
    loss={}
    for stall in (0,4):
        for level in (1,2):
            matrix={(x["lead"],x["width"]):x["missing"] for x in trials if
                    x["kind"]==1 and x["stall"]==stall and x["last"]==level}
            check(len(matrix)==64,"missing pulse phase")
            count=max((dt+w for (dt,w),bad in matrix.items() if bad),default=0)
            check(all(bad==int(dt+w<=count) for (dt,w),bad in matrix.items()),
                  "observed losing cases are not a contiguous window")
            loss[stall,level]=count
    return loss


def gaps(records):
    """Nearest actual marker or time pad in the decoded history, in 320 ns ticks."""
    minima=[]
    for kind in (4,0):
        stamps=[x["at"] for x in records if x["kind"]==kind]
        states=[x["at"] for x in records if x["kind"]==5]
        minima.append(min(abs(a-b) for a in stamps for b in states))
    return dict(marker_gap_ticks=minima[0],pad_gap_ticks=minima[1])


def jobs(data):
    rows=[]
    for i,frame in enumerate([data["head"],*data["bus"]],-1):
        pins=iter(frame["pins"])
        for job in frame["sd"]:
            dat,dma,edges=terminal(job)
            path=[next(pins) for j in range(2+len(edges))]
            check([p["value"] for p in path[:2]]==[2,3] and
                  [(p["value"],p["tick"]) for p in path[2:]]==edges and
                  job["idle"]==max(dat,dma)<job["head"]<=job["visible"],
                  "fall order disagrees with SD pins or HEAD")
            rows.append(dict(layer=i,ordinal=job["n"],sectors=job["sectors"],
                             slot=job["slot"],separation=abs(dat-dma),dat=dat,dma=dma,
                             after_idle=job["late_commit"]))
        check(next(pins,None) is None,"unused input event")
    return rows


def score(rows,window):
    counts=Counter(x["separation"] for x in rows)
    details=[]
    for x in rows:
        width=x["separation"]
        check(width==abs(x["dat"]-x["dma"]),"bad edge interval")
        if not width:
            continue
        level=1 if x["dat"]<x["dma"] else 2
        spans=[max(0,window[s,level]-width+1) for s in (0,4)]
        if any(spans):
            details.append(dict(layer=x["layer"],ordinal=x["ordinal"],slot=x["slot"],
                                sectors=x["sectors"],level=level,width=width,
                                late=x["after_idle"],free=spans[0],blocked=spans[1]))
    summary=dict(jobs=len(rows),tie=counts[0],shortest=min(t for t in counts if t),
                 free=sum(x["free"]>0 for x in details),
                 blocked=sum(x["blocked"]>0 for x in details),
                 free_offsets=sum(x["free"] for x in details),
                 blocked_offsets=sum(x["blocked"] for x in details))
    return dict(metrics=summary,histogram=dict(sorted(counts.items())),exposed=details)


def run(pulse,packed,prior):
    tests=json.loads((pulse/"pulses.json").read_text())["cases"]
    pattern=aperture(tests["stock"])
    check(all(aperture(v)==pattern for v in tests.values()),"variant moved capture boundary")
    events=json.loads((packed/"events.json").read_text())
    data={}
    for key,record in events.items():
        stats=score(jobs(record),pattern)
        stats["metrics"].update(gaps(record["trace"]["203"]["decoded"]))
        data[key]=stats
    for key,rows in json.loads((prior/"events.json").read_text()).items():
        data[key]=score(rows,pattern)
    metrics={f"{key}_{k}":v for key,item in data.items() for k,v in item["metrics"].items()}
    for group,names in (("signed",events.keys()),("live",set(data)-set(events)-{"independent"})):
        for k in ("jobs","tie","free","free_offsets","blocked","blocked_offsets"):
            metrics[group+"_"+k]=sum(data[key]["metrics"][k] for key in names)
    return dict(metrics=metrics,results=data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("pulse","packed","prior"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.pulse,args.packed,args.prior),separators=(",",":")))
