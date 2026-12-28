"""Measure the opt-in 15-bit SD delta against release timestamps on the same PI bus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from . import frame, frame_score, landing_frame
from .ledger import check
from .run import read_log
from .state_trace import activity

LONG=139
ORIGIN=0x802
LIMIT=(0x1800-ORIGIN)//2
PAD=32752


def normalized(close,words):
    n=len(words)
    check(0<n<=LIMIT and close["count"]==n and close["mode"]==LONG and
          close["status"]==0x8000+ORIGIN+2*n+0x2000*(n==LIMIT),"wrong timer arm or length")
    result=[]
    for i,w in enumerate(words):
        check(w["index"]==i and 0<=w["kind"]<8 and 0<=w["ticks"]<8192
              and 0<=w["value"]<65536,"invalid record")
        delta=(w["kind"]&3)*8192+w["ticks"]
        marker=w["kind"]>=4
        pad=not marker and w["value"]==16
        check(marker or pad and delta>=PAD or w["value"]<16,"invalid SD level or pad")
        result.append(dict(index=i,kind=4 if marker else 0 if pad else 5,ticks=delta,
                           value=0 if pad else w["value"]))
    return result


def transitions(words):
    elapsed=0
    for w in words:
        elapsed+=w["ticks"]
        if w["kind"]!=0:
            yield w["kind"],w["value"],elapsed


def compare(ref,reduced):
    shifts=[]
    for (ka,va,ta),(kb,vb,tb) in zip(transitions(ref),transitions(reduced),strict=True):
        check((ka,va)==(kb,vb),"lost or invented a marker or SD transition")
        shifts.append(tb-ta)
    check(max(map(abs,shifts))<=1,"timestamp drift beyond one tick")
    return dict(events=len(reduced),saved=len(ref)-len(reduced),remaining=LIMIT-len(reduced),
                exact=shifts.count(0),different=len(shifts)-shifts.count(0),
                largest=max(map(abs,shifts)),first=min(shifts),last=max(shifts),
                extended=sum(x["kind"]!=0 and x["ticks"]>=8192 for x in reduced),
                both_bits=sum(x["kind"]!=0 and x["ticks"]>=24576 for x in reduced))


def programs(root):
    windows,tail=frame.programs(root)
    yield "q4",windows,tail
    for donor,tag,w,after,_ in landing_frame.programs(root,("resident1",),("ringvalue611",)):
        yield "w8",w,after


def run(root,build):
    tasks=[]
    for name,w,tail in programs(root):
        src,_=frame.files(build,name,LONG)
        data=frame.render(w,tail)
        if not src.exists():
            with src.open("x") as f:
                f.write(data)
        check(src.read_text()==data,"changed trace scenario")
        tasks.extend((build,name,mode) for mode in (LONG,11))
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(lambda a:frame.execute(*a),tasks))
    check(all(ok),"unexpected timer simulator result")


def score(root,build,q4,land):
    base=json.loads((q4/"events.json").read_text())
    landing=json.loads((land/"events.json").read_text())["resident1_ringvalue611"]
    original={"q4":dict(bus=base["bus"],**base["arms"]["release"]),"w8":landing}
    raw,results,metrics={},{},{}
    for name,w,tail in programs(root):
        ref=original[name]
        frames=raw[name]={}
        for mode in (11,LONG):
            src,log=frame.files(build,name,mode)
            check(src.read_text()==frame.render(w,tail),"wrong frame image")
            bus,close,words=frame_score.decode(read_log(log,"FRAME_OK"),mode,w,tail)
            check(bus==ref["bus"] and all(v==ref["close"][k] for k,v in close.items()
                  if k not in ("count","mode","status")),"recording perturbed the bus")
            if mode==11:
                old=frame_score.status("ordinary",close,words)
                check(old["full"] and words==ref["words"][:2048],"changed default recorder")
            else:
                mapped=normalized(close,words)
                check(len(mapped)<LIMIT,"truncated timer capture")
                marks,span=frame_score.timeline(bus,mapped)
                counts=activity(mapped)
                check(counts["dat"]==counts["dma"]==close["stops"],"absent SD busy edge")
            frames[str(mode)]=dict(close=close,words=words)
        frames["decoded"]=mapped
        r=results[name]=compare(ref["words"],mapped)
        r.update(default_lost=len(ref["words"])-old["events"],release=len(ref["words"]),
                 skew=span,markers=counts["markers"],pads=counts["time_only"],states=counts["states"],
                 dat=counts["dat"],dma=counts["dma"],last_marker=marks[-1]["marker"],
                 bound=counts["markers"]+counts["states"]+sum(x["ticks"] for x in mapped)//PAD,
                 words=sum(x["end"]["words"] for x in bus),
                 jobs=sum(x["end"]["jobs"] for x in bus),requests=sum(x["end"]["requests"] for x in bus))
        check(r["bound"]<=LIMIT and r["bound"]>=r["events"],"inconsistent pad bound")
        metrics.update({name+"_"+k:v for k,v in r.items()})
    return raw,dict(metrics=metrics,results=results)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--score",nargs=3,type=Path,metavar=("Q4","LANDING","OUT"))
    args=parser.parse_args()
    if not args.score:
        run(args.root.resolve(),args.build.resolve())
        return
    q4,land,out=args.score
    raw,summary=score(args.root.resolve(),args.build.resolve(),q4,land)
    out.mkdir(parents=True,exist_ok=True)
    for name,content in (("events",raw),("summary",summary)):
        with (out/(name+".json")).open("x") as f:
            json.dump(content,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
