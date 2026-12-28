"""Intersect pulse collision phases with the actual serialized PI transfers."""
import argparse
import json
from pathlib import Path

from .ledger import check
from .state_edges import terminal


def active(row,layer):
    job=layer["sd"][row["ordinal"]]
    dat,dma,fall=terminal(job)
    first,last=sorted((dat,dma))
    check((row["sectors"],row["slot"],row["width"],row["level"])==
          (job["sectors"],job["slot"],last-first,fall[0][0]) and
          all((value,tick) in {(p["value"],p["tick"]) for p in layer["pins"]}
              for value,tick in fall),"unmatched terminal state")
    # Each tested losing offset corresponds to a marker strobe this many
    # clocks before the first fall. Include a clock on each side when
    # comparing the negative-edge state monitor to the PI transaction.
    start=first-row["blocked"]+1
    pi=layer["pi"]
    def margin(p):
        return min(start-p["first"],p["end"]-first)
    best=max(pi,key=margin)
    blocked=margin(best)>=1
    return dict(**row,start=start,first_fall=first,idle=last,commit=job["commit"],
                head=job["head"],visible=job["visible"],occupied=int(blocked),
                span=margin(best),pi=best["index"],pi_first=best["first"],
                pi_end=best["end"],pi_bytes=best["size"] if "size" in best else best["length"])


def summarize(records):
    covered=[x for x in records if x["occupied"]]
    return dict(checked=len(records),inside=len(covered),unresolved=len(records)-len(covered),
                without_stall=sum(x["free"]>0 for x in records),
                exposed_without_stall=sum(x["free"]>0 and not x["occupied"] for x in records),
                late=sum(x["commit"]>x["idle"] for x in records),
                least=min((x["span"] for x in covered),default=0))


def run(profile,signed,q4,extra):
    def read(folder,name="events.json"):
        return json.loads((folder/name).read_text())
    frames=read(signed)
    attention=read(extra)
    other=dict(continuous=read(q4),**attention)
    entries=read(profile,"summary.json")["results"]
    check(set(entries)==set(frames)|set(other)|{"independent"},"missing schedule")
    result=[]
    for label,data in {**frames,**other}.items():
        for row in entries[label]["exposed"]:
            i=row["layer"]
            window=data["head"] if i<0 else data["bus"][i]
            result.append(dict(frame=label,**active(row,window)))
    metrics={}
    for name,keys in (("signed",frames),("live",other)):
        observations=summarize([x for x in result if x["frame"] in keys])
        metrics.update({name+"_"+key:value for key,value in observations.items()})
    return dict(metrics=metrics,results=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("profile","signed","q4","extra"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.profile,a.signed,a.q4,a.extra),separators=(",",":")))
