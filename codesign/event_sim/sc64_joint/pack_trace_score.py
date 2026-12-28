"""Reconcile variable-length SD records with all bus transitions in a single capture."""
import json

from .ledger import check
from .pack_trace import cases,parse
from .read_feedback import verify
from .replay_score import records
from .run import read_log
from .signed_handoff import files
from .signed_handoff_score import timeline,consume,check_case
from .window_trace_score import PAD


BASE={0:0x800,11:0x800,203:0x804,233:0x808,235:0x806}


def decode(mode,status,raw):
    """Read only complete records within the index returned before disarming."""
    diagnostic=mode in (233,235)
    compact=mode==203 or diagnostic
    base=BASE.get(mode,0)
    n=len(raw)
    full=base+n in ((0x17ff,0x1800) if compact else (0x1800,))
    expected=base+n+(0x8000 if mode else 0)+(0x2000 if full else 0)
    check(mode in BASE and (mode or not raw) and base+n<=0x1800 and
          status==expected and all(0<=v<=65535 for v in raw),"bad trace status or extent")
    out=[]
    i=at=0
    while i<n:
        start=i
        tag=raw[i]>>13
        delta=raw[i]&8191
        i+=1
        if diagnostic and tag==7:
            kind,value=7,delta>>12
            delta&=4095
        elif compact and tag<4:
            kind,value=5,tag
        elif compact and tag==6:
            kind,value=0,0
        else:
            check(tag in ((4,5) if compact else (0,4,5)) and i<n,
                  "unknown or partial trace record")
            kind,value=tag,raw[i]
            i+=1
        if diagnostic and kind==5 and value in (16,17):
            check(delta>=4096,"redundant long phase")
            kind,value=7,value-16
        at+=delta
        if kind==0:
            check(delta>=PAD and value==0,"short or malformed time pad")
        elif kind==5:
            check(value<16 and (not compact or i-start==1 or value>=4),
                  "invalid or redundant SD level")
        out.append(dict(word=start,width=i-start,kind=kind,value=value,ticks=delta,at=at))
    return out,full


def reconcile(head,bus,rows,complete):
    """Match all returned levels and marker boundaries, including zero deltas."""
    phases=[head,*bus]
    frames=[(0,0)]
    count=len(head["pins"])
    for i,b in enumerate(bus):
        frames.append((0x6201+2*i,count))
        count+=len(b["pins"])
        frames.append((0x6202+2*i,count))
    frames.append((0x62ff,count))
    events=[(b["start"]["origin"]+p["tick"],p["value"]) for b in phases for p in b["pins"]]
    seen=markers=pads=extended=0
    skew=[]
    for w in rows:
        if w["kind"]==4:
            check(markers<len(frames) and (w["value"],seen)==frames[markers],
                  "unexpected marker position")
            markers+=1
        elif w["kind"]==0:
            pads+=1
        else:
            check(seen<len(events) and events[seen][1]==w["value"],"lost or wrong SD edge")
            skew.append(events[seen][0]-32*w["at"])
            extended+=int(w["value"]>=4)
            seen+=1
    spread=max(skew)-min(skew) if skew else 0
    check(spread<=31 and (not complete or (markers==len(frames) and seen==len(events)
          and rows[-1]["kind"]==4 and rows[-1]["value"]==0x62ff)),
          "missing edge, wrong timestamp or incomplete capture")
    bound=len(events)+2*len(frames)+extended+(rows[-1]["at"]//PAD if rows else 0)
    return dict(events=len(rows),markers=markers,pads=pads,states=seen,extended=extended,
                skew=spread,missing=len(events)-seen,zero_delta=sum(w["ticks"]==0 for w in rows),
                time15_min=len(events)+len(frames),bound=bound if complete else None)


def readback(text,mode):
    check(text.splitlines().count("FRAME_OK")==1 and not any(
          bad in text for bad in ("FAIL","%Error","MODEL fifo overflow")),"invalid capture")
    close,=records(text,"PCLOSE","mode status first end base words".split())
    values=records(text,"PHALF",("i","value"))
    check(close["mode"]==mode and close["base"]==BASE.get(mode) and
          len(values)==close["words"] and all(i==r["i"] for i,r in enumerate(values)),
          "wrong recording or read order")
    raw=[x["value"] for x in values]
    rows,full=decode(mode,close["status"],raw)
    return close,raw,rows,full


def reduce(text,mode,series,tr,windows):
    check(text.splitlines().count("HANDOFF_OK")==1,"incomplete signed handoff")
    close,raw,rows,full=readback(text,mode)
    head,_,bus,layers=timeline(text,series,windows,tr,marked=True)
    first=head["start"]["origin"]
    end,=records(text,"FRETURN","at jobs cmds slot".split())
    jobs=len(head["sd"])+sum(len(b["sd"]) for b in bus)
    check(first==close["first"] and end["at"]==bus[-1]["close"]["end"] and
          close["end"]-end["at"] in (181,182) and end["jobs"]==jobs and
          end["cmds"]==series.plan["start"]%64+2*jobs and
          end["slot"]==(jobs+series.plan["start"])%64 and full==(mode==11),
          "unexpected saturation, ring phase or capture endpoint")
    ordinary=[x for x in rows if x["kind"]!=7]
    stats=reconcile(head,bus,ordinary,mode in (203,235))
    used=consume(series,head,bus,windows)
    size=0x1800-close["base"]
    stats.update(words=len(raw),remaining=size-len(raw),full=int(full),jobs=jobs,
                 status=close["status"],used=len(used),reads=len(head["pi"])+sum(len(b["pi"]) for b in bus),
                 elapsed=end["at"]-first,marked=sum(r["metrics"]["markers"] for r in layers),
                 worst_floor=min(r["minimum"] for r in layers),
                 readout_floor=min(p["floor"] for p in head["pi"]),
                 row_probes=sum(len(r["probes"]) for r in layers),
                 row_hits=sum(q["clear"] for r in layers for q in r["probes"]),
                 pi_bytes=head["end"]["bytes"]+sum(b["end"]["words"]*2 for b in bus),
                 sectors=sum(q["sectors"] for b in [head,*bus] for q in b["sd"]),
                 late_commit=sum(q["late_commit"] for b in [head,*bus] for q in b["sd"]),
                 marker_tail=close["end"]-end["at"])
    if mode in (203,235):
        stats["events"]=len(rows)
        stats["bound"]+=sum(x["width"] for x in rows if x["kind"]==7)
        # All markers after the arm are identical independent PI writes.
        # Compare deltas against completed strobes, ignoring their common offset.
        ends=[t for b in bus for t in (b["start"]["origin"],b["close"]["end"])]
        tags=[w["at"] for w in rows if w["kind"]==4][1:]
        residual=[t-32*u for t,u in zip([*ends,close["end"]],tags,strict=True)]
        stats["marker_skew"]=max(residual)-min(residual)
        check(stats["marker_skew"]<=32,"misaligned layer timestamp")
        check(sum(w["width"] for w in rows)==len(raw)<=stats["bound"]<=size,
              "capture exceeds conservative bound")
    return dict(head=head,bus=bus,final=end),dict(raw=raw,decoded=rows,close=close),stats


def compare(default,packed):
    """The legacy capture fills first. Require an exact common prefix."""
    a=default["decoded"]
    b=packed["decoded"]
    def key(x):
        return x["kind"],x["ticks"],x["value"]
    check(len(a)<len(b) and all(key(x)==key(y) for x,y in zip(a,b)),
          "default prefix changed")
    marker=next(x for x in reversed(a) if x["kind"]==4)
    return dict(prefix=len(a),last_marker=marker["value"],last_ticks=a[-1]["at"],
                beyond_prefix=len(b)-len(a),ticks=b[-1]["at"],
                missing_ticks=b[-1]["at"]-a[-1]["at"])


def marker_cost(previous,now,stats):
    """Compare the new marked interval with the unmarked signed-fill control."""
    first=previous["head"]["start"]["origin"]
    last=previous["final"]["at"]
    elapsed=last-first
    adjusted=stats["elapsed"]-elapsed-stats["marked"]
    def fields(xs,names):
        return [tuple(x[name] for name in names) for x in xs]
    drift=[]
    for old,new in zip([previous["head"],*previous["bus"]],[now["head"],*now["bus"]],strict=True):
        signature=("slot","cart","sectors","lba")
        check(fields(old["sd"],signature)==fields(new["sd"],signature),"different SD payload")
        if "open" in old:
            signature=("cart","size","rank","offset","source","need","ack")
            check(fields(old["pi"],signature)==fields(new["pi"],signature),
                  "instrumentation changed PI schedule")
        a=old["start"]["origin"]
        b=new["start"]["origin"]
        for x,y in zip(old["sd"],new["sd"],strict=True):
            drift.append((b+y["head"]-now["head"]["start"]["origin"])-(a+x["head"]-first))
    return dict(unmarked=elapsed,marker_delta=stats["elapsed"]-elapsed,
                beyond_marker=adjusted,first_shift=now["head"]["start"]["origin"]-first,
                min_head_shift=min(drift),max_head_shift=max(drift))


def score(root,build,prior):
    evidence,results,metrics={},{},{}
    for d,mode,s,tr,windows,_,_,log in cases(root,build,prior):
        text=read_log(log,"HANDOFF_OK")
        bus,raw,stats=reduce(text,mode,s,tr,windows)
        if mode==0:
            evidence[d]=dict(**bus,trace={})
            results[d]={}
        record=evidence[d]
        check(all(record[key]==value for key,value in bus.items()),
              "recording changed service")
        key=str(mode)
        record["trace"][key]=raw
        if mode==203:
            stats.update(compare(record["trace"]["11"],raw))
            baseline=read_log(files(prior,d,"all")[2],"HANDOFF_OK")
            _,old=check_case(baseline,s,tr,windows)
            stats.update(marker_cost(old,bus,stats))
            replay=[verify(w,b,d) for w,b in zip(windows,bus["bus"],strict=True)]
            record["replay"]=replay
            for name in ("reads","idle","checked_pi","posts"):
                stats["guest_"+name]=sum(x[name] for x in replay)
        results[d][key]=stats
        metrics.update({f"{d}_{key}_{k}":v for k,v in stats.items() if v is not None})
    return evidence,dict(metrics=metrics,results=results)


def cli():
    paths,out=parse(__doc__,score=True)
    raw,summary=score(*paths)
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (("events",raw),("summary",summary)):
        with (out/(name+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
