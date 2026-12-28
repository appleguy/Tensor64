"""Separate first-byte delay, in-stream waits and list completion by PI readback."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from . import phase_trace as p
from .frame_score import layer_bus
from .ledger import check
from .pack_trace_score import BASE,readback,reduce
from .run import read_log
from .signed_handoff_score import pin_edges
from .state_edges import terminal


def phases(frames,words,mode,gap):
    """Compare the trace decoder against independent source strobes at each command."""
    scale=1 if mode==p.FAST else 32
    observed=iter(w for w in words if w["kind"] in (5,7))
    shifts=[]
    history=[]
    for layer,b in frames:
        origin=b["start"]["origin"]
        pins=iter(b["pins"])
        for x in b["sd"]:
            dat,dma,fall=terminal(x)
            active=[next(pins) for _ in range(2+len(fall))]
            # State 2 is DAT busy. State 3 adds read DMA after setup.
            rise,dma_rise=active[0]["tick"],active[1]["tick"]
            expected=[(5,2,rise),(5,3,dma_rise),(7,0,x["rx_first"])]
            expected.extend((5,z,t) for z,t in fall)
            expected.append((7,1,x["head"]))
            instants=[]
            for kind,value,clock in expected:
                r=next(observed,None)
                check(r is not None and (r["kind"],r["value"])==(kind,value),"missing level, first byte or retirement")
                instants.append(scale*r["at"])
                shifts.append(origin+clock-instants[-1])
            # RX_WAIT -> RX on the accepted start token. The first 8 bits
            # take two more rising SD edges. This is specific to mode 3.
            start=x["rx_first"]-4
            mandatory=2*(1042*x["sectors"]-1)
            before=start-rise
            inside=dat-start-mandatory
            tail=x["head"]-max(dat,dma)
            check(inside==2*(gap+1)*(x["sectors"]-1) and
                  before+mandatory+inside==dat-rise and tail>0,
                  "unaccounted DAT wait or early list completion")
            end=instants[3 if dat<=dma else 4]
            est_before=instants[2]-instants[0]-4
            est_inside=end-instants[2]+4-mandatory
            est_tail=instants[-1]-instants[-2]
            history.append(dict(layer=layer,job=x["n"],slot=x["slot"],sectors=x["sectors"],
                                price=x["price"],rise=rise,dma_rise=dma_rise,rx_first=x["rx_first"],dat=dat,dma=dma,
                                commit=x["commit"],retirement=x["head"],visible=x["visible"],
                                before=before,framing=mandatory,inside=inside,tail=tail,
                                trace_before=est_before,trace_inside=est_inside,trace_tail=est_tail,
                                frame=origin,extra=before-2*x["price"]))
        check(next(pins,None) is None,"unconsumed pin level")
    check(next(observed,None) is None and history,"partial or extra observations")
    stats=dict(jobs=len(history),scale=scale,span=max(shifts)-min(shifts),
               phase_records=sum(w["kind"]==7 for w in words),
               phase_pairs=sum(w["kind"]==7 and w["width"]==2 for w in words),
               marker_count=sum(w["kind"]==4 for w in words),
               pads=sum(w["kind"]==0 for w in words),
               extended=sum(w["width"]==2 and w["kind"]==5 for w in words),
               states=sum(w["kind"]==5 for w in words),
               entries=len(words),words=sum(w["width"] for w in words))
    stats["remaining"]=0x1800-BASE[mode]-stats["words"]
    for k in ("before","inside","tail"):
        err=[abs(x[k]-x["trace_"+k]) for x in history]
        stats[k+"_error"]=max(err)
        stats[k+"_exact"]=err.count(0)
        stats[k+"_sum"]=sum(x[k] for x in history)
    stats["sectors"]=sum(x["sectors"] for x in history)
    stats["framing_sum"]=sum(x["framing"] for x in history)
    stats["setup_min"]=min(x["dma_rise"]-x["rise"] for x in history)
    stats["setup_max"]=max(x["dma_rise"]-x["rise"] for x in history)
    stats["extra_min"]=min(x["extra"] for x in history)
    stats["extra_max"]=max(x["extra"] for x in history)
    return history,stats


def compact(words):
    return [(w["kind"],w["value"],w["at"]) for w in words if w["kind"] in (4,5)]


def short(root,build,*,defer=False):
    traces={}
    metrics={}
    for w,mode,_,log in p.single(root,build,defer=defer):
        text=read_log(log,"FRAME_OK")
        close,raw,words,full=readback(text,mode)
        bus=layer_bus(text,w,close["first"])
        pin_edges(bus)
        check(not full and text.splitlines().count("LEDGER_OK")==1 and
              close["end"]-bus["close"]["end"] in (181,182) and
              [x["value"] for x in words if x["kind"]==4]==[0,0x6201,0x6202,0x62ff] and
              words[-1]["kind"]==4,"bad short frame")
        record=traces[str(mode)]=dict(close=close,raw=raw,decoded=words)
        if mode==p.PACKED:
            reference=bus
            baseline=compact(words)
            check([x["value"] for x in words if x["kind"]==5]==[x["value"] for x in bus["pins"]],
                  "base capture dropped a level")
            continue
        check(bus==reference,"recording altered the short-frame bus")
        if mode==p.SLOW:
            check(compact(words)==baseline,"slow phase labels shifted a state or marker")
        history,m=phases([(0,bus)],words,mode,20 if defer else 4)
        record["history"]=history
        metrics.update({str(mode)+"_"+k:v for k,v in m.items()})
    return dict(bus=reference,traces=traces),metrics


def compare_pi(prev,curr):
    """Distinguish occupancy margin from PI transfer or guest decision changes."""
    diffs=[]
    for a,b in zip(prev["pi"],curr["pi"],strict=True):
        check(a.keys()==b.keys() and all(a[k]==b[k] for k in a if k!="minimum"),
              "delay split moved guest PI or ACK")
        diffs.append(b["minimum"]-a["minimum"])
    check(all(prev["end"][k]==curr["end"][k] for k in prev["end"] if k!="under_pi"),
          "delay split changed aggregate service")
    return dict(pi_transfers=len(diffs),minimum_changed=sum(x!=0 for x in diffs),
                minimum_lower=sum(x<0 for x in diffs),minimum_higher=sum(x>0 for x in diffs),
                minimum_delta_min=min(diffs),minimum_delta_max=max(diffs),
                minimum=prev["end"]["minimum"],shift_overlap=curr["end"]["under_pi"]-prev["end"]["under_pi"],
                unchanged_pi_sequence=1)


def pair(root,build,changed):
    base,m=short(root,build)
    alt,a=short(root,changed,defer=True)
    def series(rec,mode=p.FAST):
        return rec["traces"][str(mode)]
    prev,curr=base["bus"],alt["bus"]
    raw_equal=series(base,p.PACKED)["raw"]==series(alt,p.PACKED)["raw"]
    detail=[]
    for i,(x,y) in enumerate(zip(series(base)["history"],series(alt)["history"],strict=True)):
        same=("job","slot","sectors","framing")
        check(all(x[k]==y[k] for k in same),"workload changed")
        dist=32*(x["sectors"]-1)
        check(x["before"]-y["before"]==y["inside"]-x["inside"]==dist and
              x["dat"]-x["rise"]==y["dat"]-y["rise"] and
              x["trace_before"]-y["trace_before"]==y["trace_inside"]-x["trace_inside"]==dist,
              "wrong command-local deferral")
        lo,hi=series(base,p.SLOW)["history"][i],series(alt,p.SLOW)["history"][i]
        detail.append(dict(job=i,sectors=x["sectors"],slot=x["slot"],shift=dist,
                           slow_difference=lo["trace_before"]-hi["trace_before"],
                           dat=y["dat"]-x["dat"],commit=y["commit"]-x["commit"],
                           head=y["retirement"]-x["retirement"],seen=y["visible"]-x["visible"]))
    for row in (m,a):
        check(row["233_span"]==0 and row["235_span"]<=31,"phase timestamp mismatch")
    metrics={"base_"+k:v for k,v in m.items()}
    metrics.update({"shift_"+k:v for k,v in a.items()})
    metrics.update(compare_pi(prev,curr))
    metrics.update(shifted=sum(x["shift"] for x in detail),same_packed=int(raw_equal),
                   same_pi=int(prev["pi"]==curr["pi"]),same_posts=int(prev["posts"]==curr["posts"]),
                   same_reads=int(prev["reads"]==curr["reads"]),same_levels=int(prev["pins"]==curr["pins"]),
                   shift_end=curr["close"]["end"]-prev["close"]["end"],
                   slow_exact=sum(x["slow_difference"]==x["shift"] for x in detail),
                   sd_same=sum(x["dat"]==0 for x in detail),head_same=sum(x["head"]==0 for x in detail),
                   commit_moved=sum(x["commit"]!=0 for x in detail),
                   max_commit_shift=max(abs(x["commit"]) for x in detail))
    return dict(base=base,shift=alt),dict(metrics=metrics,details=detail)


def whole(root,build,prior,control):
    baseline=json.loads((control/"events.json").read_text())
    histories,metrics,results={},{},{}
    for d,mode,s,tr,w,_,_,log in p.handoffs(root,build,prior):
        bus,record,measure=reduce(read_log(log,"HANDOFF_OK"),mode,s,tr,w)
        ref=baseline[d]
        check(all(ref[name]==value for name,value in bus.items()),"instrumentation changed the buses")
        if mode==p.PACKED:
            check(record==ref["trace"][str(mode)],"packed compatibility mode changed")
            continue
        check(compact(record["decoded"])==compact(ref["trace"][str(p.PACKED)]["decoded"]),
              "ordinary SD edge or marker drifted")
        frames=[(-1,bus["head"]),*enumerate(bus["bus"])]
        h,stats=phases(frames,record["decoded"],mode,4)
        check(stats["span"]<=31 and stats["phase_records"]==2*measure["jobs"]
              and measure["remaining"]==stats["remaining"] and
              max(stats[k+"_error"] for k in ("before","inside","tail"))<32,
              "bad interval, index or command count")
        stats.update(bound=measure["bound"],status=measure["status"],elapsed=measure["elapsed"],
                     wraps=sum(x["slot"]==63 for x in h),
                     after_idle=sum(x["commit"]>max(x["dma"],x["dat"]) for x in h))
        def aggregate(seq):
            jobs=list(seq)
            return dict(n=len(jobs),mean_pre=sum(x["before"] for x in jobs)/len(jobs),
                        min_pre=min(x["before"] for x in jobs),max_pre=max(x["before"] for x in jobs),
                        mean_stream=sum(x["inside"] for x in jobs)/len(jobs),
                        mean_tail=sum(x["tail"] for x in jobs)/len(jobs))
        groups={n:aggregate(seq) for n,seq in groupby(sorted(h,key=lambda x:x["sectors"]),
                                                      key=lambda x:x["sectors"])}
        histories[d]=dict(trace=record,history=h)
        results[d]=dict(metrics=stats,sectors=groups)
        metrics.update({d+"_"+k:v for k,v in stats.items()})
    check(len(histories)==2,"missing timing profile")
    return histories,dict(metrics=metrics,results=results)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","build","out"):
        parser.add_argument(key,type=Path)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--defer",type=Path)
    sources.add_argument("--full",nargs=2,type=Path,metavar=("PRIOR_BUILD","REFERENCE"))
    parser.add_argument("--summary-only",action="store_true",
                        help="emit just the reduction for an existing set of logs")
    args=parser.parse_args()
    root,build=args.root.resolve(),args.build.resolve()
    if args.defer:
        raw,summary=pair(root,build,args.defer.resolve())
    else:
        raw,summary=whole(root,build,*(x.resolve() for x in args.full))
    if args.summary_only:
        print(json.dumps(summary,separators=(",",":")))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("summary",summary),("events",raw)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
