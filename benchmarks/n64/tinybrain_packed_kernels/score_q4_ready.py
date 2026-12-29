"""Replay a Q4 ready-format kernel test and the separate physical TB4S baseline."""
import json
from pathlib import Path
from statistics import mean
import sys

from score_q4_strip import ORDER, check

ARMS = ("strip", "dot", "ready")
CODES = (832,1344,1824)
TABLES = (16,16,32)


def diagnose(slabs, arm, events, summary, elapsed):
    # For the halt record only the polling portion is disjoint from the
    # intervening folds. Never add launch-to-halt across the CPU samples.
    n = 8*slabs
    expected = [("i",4096,CODES[arm]),("i",4000,TABLES[arm])]
    for g in range(8):
        expected.append(("s",g,0))
        start = 0 if not g else g*slabs-1
        expected.extend(("f",i,0) for i in range(start,(g+1)*slabs-1))
    expected.extend([("h",0,0),("f",n-1,0)])
    check([e[:3] for e in events]==expected,"release, DMA or fold order")
    check(summary==dict(slabs=slabs,arm=arm,events=len(events),starts=1,signals=8,
                        folds=n,cpu_dma=2,bytes=CODES[arm]+TABLES[arm],bad=0),"event totals")
    parts = dict(i=0,s=0,h=0,f=0)
    last = 0
    for kind, _, _, lo, poll, hi, ready in events:
        begin = poll if kind=="h" else lo
        check(0<=lo<=poll<=hi<=elapsed and last<=begin and ready in (0,1),"bad bracket")
        parts[kind] += hi-begin
        last=hi
    check(events[1][5]<=events[-2][3]<=events[2][3],"launch order")
    return dict(elapsed=elapsed,load=parts["i"],signal=parts["s"],halt=parts["h"],
                fold=parts["f"],other=elapsed-sum(parts.values()),
                terminal_fold_included=events[-1][5]-events[-1][3],
                after_halt_included=elapsed-events[-2][5],
                first_ready=sum(e[-1] for e in events if e[0]=="s"),
                boundaries=events)


def score(text):
    events, summary, order, audit = [], None, [], []
    rows={w:[[] for _ in ARMS] for w in (512,768)}
    diag={w:{} for w in rows}
    trailer=[]
    for line in text.splitlines():
        if not line.startswith(("QS,","QR,","TBPK,END","TBPK,FAIL")):
            continue
        _, typ, *data=line.split(",")
        if line.startswith(("TBPK,","QR,BITS","QR,END")):
            trailer.append(line)
        elif typ=="A":
            s,t,a,n,raw,bits,bad=map(int,data)
            check(n==8*s and raw==bits==bad==0,"result audit")
            audit.append((s,t,a))
        elif typ=="E":
            s,a,k,*values=data
            check(summary is None,"late event")
            events.append((int(s),int(a),k,*map(int,values)))
        elif typ=="D":
            check(summary is None,"duplicate diagnostic")
            summary={k:int(v) for k,v in (field.split("=") for field in data)}
        elif typ=="W":
            w,a,r,d,warm,start,joined,end,tag,bad=map(int,data)
            dt=(joined-start)%2**32
            wall=(end-start)%2**32
            check(0<dt<=wall<2**31 and not bad and tag==(8,31,32)[a],"call or residency")
            order.append((w,a,r,d,warm))
            if d:
                check(all(e[:2]==(w//256,a) for e in events),"crossed samples")
                diag[w][ARMS[a]]=diagnose(w//256,a,[e[2:] for e in events],summary,dt)
                events,summary=[],None
            else:
                check(not events and summary is None,"events in lean")
                rows[w][a].append(dict(project=dt,through_drain=wall if warm else None))
        else:
            raise ValueError(line)
    check(not events and summary is None and trailer==[
        "QR,BITS,words=65664,distinct=65536,bad=0",
        "QR,END,checks=94,integer=12800,output=6016,bad=0",
        "TBPK,END,cases=15,bad=0"],"terminal")
    check(audit==[(s,t,a) for s in (2,3) for t in range(5) for a in (0,1,2,0)],"preflights")
    expected=[(a,i,0,j) for i,a in enumerate(ORDER) for j in (0,1)]+[(a,a,1,0) for a in range(3)]
    check(order==[(w,*row) for w in rows for row in expected],"matched order")
    out={}
    for w, arms in rows.items():
        def counts(a,warm=1,field="project"):
            return [r[field] for r in arms[a][warm::2]]
        out[w]=dict(lean={name:dict(cold=mean(counts(a,0)),warm=mean(counts(a)),
                          warm_drained=mean(counts(a,1,"through_drain")),pairs=arms[a])
                          for a,name in enumerate(ARMS)},diag=diag[w])
        for a,b in ((0,1),(1,2),(0,2)):
            out[w][ARMS[a]+"_minus_"+ARMS[b]]=[x-y for x,y in zip(counts(a),counts(b))]
    return out


def resources():
    from codesign.tick_e2e.imem_paging import ImemPageModel
    fit=ImemPageModel().halted
    out={}
    for a,name in enumerate(ARMS):
        image=CODES[a]
        line=dict(image=image,constants=TABLES[a],estimate_imem=fit.predict_ticks(image),
                  fit_interval=fit.interval_ticks(image))
        for w in (512,768):
            n=w//32
            tile=1184 if a==2 else 1152
            raw=128 if a==2 else 64
            warm=w//256*528+n*(raw+tile)
            line[w]=dict(warm_bytes=warm,cold_bytes=warm+image+TABLES[a],launches=1,
                         payload_commands=w//256+n+9,weight_bytes=n*tile,
                         return_bytes=n*raw,cpu_trailer_bytes=n*(1184-tile))
        out[name]=line
    return out


def physical(data):
    cap=data["strip"]["captures"]["strip-strip"]
    ref=cap["result"]
    check(data["matched"] and not data["run_mismatches"] and ref["physical"] and
          cap["rom"]=="e9455c51114db6799c1a384e93e70c67c2ea47dd06900e0288a87de3b9f5a1d5"
          and not ref["qcheck"]["diff"] and ref["hz"]==46875000,"TB4S baseline")
    result={}
    for role in ("q","k","o","gate","up","down_q4"):
        cells=[ref["phases"][i]["qstrip"][role] for i in (2,3,4)]
        check(all(0<c["fold"]<=c["first"]<=c["ticks"] for c in cells),"fold nesting")
        result[role]=dict(calls_per_decode=mean(c["calls"] for c in cells),
                          inclusive_ms_per_decode=mean(c["ticks"] for c in cells)/46875,
                          first=[c["first"] for c in cells],fold=[c["fold"] for c in cells])
    return result


if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    d=Path(sys.argv[1])
    result=dict(physical_control_only=physical(json.loads(Path(sys.argv[2]).read_text())),
                ares_count=score((d/"ares2.log").read_text()),geometry=resources(),
                link=json.loads((d/"link.log").read_text()))
    print(json.dumps(result,indent=2))
