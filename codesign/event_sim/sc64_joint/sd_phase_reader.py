"""Recover mode-3 read intervals using only returned halfwords and issued lengths."""
import argparse
import json
from pathlib import Path

from .ledger import check
from .pack_trace_score import BASE,decode


def read(mode,status,raw,sectors,markers):
    """Parse clean independent reads without simulated times or model prices.

    Times are 100 MHz clocks relative to arm. Quantization is applied at
    the source. The interpreted token offset assumes fast 4-bit RX.
    """
    check(mode in (233,235),"not an SD phase mode")
    unit=1 if mode==233 else 32
    check(all(type(x) is int for x in raw),"invalid halfword")
    words,full=decode(mode,status,raw)
    check(not full and sectors and all(type(n) is int and 1<=n<=256 for n in sectors),
          "need a bounded, complete sequence of independent reads")
    keep=[x for x in words if x["kind"]]
    check(len(markers)>=2 and markers[0]==0 and
          [(x["kind"],x["value"]) for x in (keep[:1]+keep[-1:])]==[(4,0),(4,markers[-1])],
          "missing arm or terminal marker")
    stream=iter(keep)
    found=[]
    jobs=[]
    def fetch(kind,legal):
        row=next(stream,None)
        check(row and row["kind"]==kind and row["value"] in legal,
              "missing or unexpected phase, SD state or marker")
        return row["at"]*unit,row["value"]
    # The list command starts with DAT and then memory DMA. Each pulse
    # sequence is self-delimited by a retirement. No internal edge list.
    for x in stream:
        if x["kind"]==4:
            found.append(x["value"])
            continue
        check((x["kind"],x["value"])==(5,2) and len(jobs)<len(sectors),
              "not a clean independent mode-3 read")
        n=sectors[len(jobs)]
        rise=x["at"]*unit
        dma,_=fetch(5,(3,))
        first,_=fetch(7,(0,))
        fall,level=fetch(5,(0,1,2))
        idle=fetch(5,(0,))[0] if level else fall
        dat_end=fall if level in (0,1) else idle
        head,_=fetch(7,(1,))
        framing=2*(1042*n-1)
        before=first-4-rise
        inside=dat_end-(first-4)-framing
        check(min(before,inside)>=1-unit,"observations shorter than mandatory framing")
        jobs.append(dict(index=len(jobs),sectors=n,dat_rise=rise,dma_rise=dma,rx_first=first,
                         dat_fall=dat_end,idle=idle,head=head,before=before,inside=inside,
                         tail=head-idle,framing=framing,intermediate=level))
    check(len(jobs)==len(sectors) and found==markers,"wrong number of commands or markers")
    return dict(clocks_per_tick=unit,records=len(words),jobs=jobs)


def direct(record):
    mode=record["mode"]
    check(mode in (233,235) and record["initial_status"]==0x8000+BASE[mode]+2,
          "mismatched recorder origin")
    return read(mode,record["status"],record["raw"],record["sectors"],record["markers"])


def compare(record,counts,markers,expected):
    mode=record["close"]["mode"]
    data=read(mode,record["close"]["status"],record["raw"],counts,markers)
    errors={field:[] for field in ("before","inside","tail")}
    common=[]
    for x,y in zip(data["jobs"],expected,strict=True):
        check(x["sectors"]==y["sectors"],"order changed")
        for key in errors:
            check(x[key]==y["trace_"+key],"different independent decode")
            errors[key].append(abs(x[key]-y[key]))
        for left,right in (("dat_rise","rise"),("dma_rise","dma_rise"),("rx_first","rx_first"),
                           ("dat_fall","dat"),("head","retirement")):
            common.append(y["frame"]+y[right]-x[left])
    span=max(common)-min(common)
    check(span<data["clocks_per_tick"] and
          max(max(v) for v in errors.values())<data["clocks_per_tick"],"trace time drift")
    m=dict(jobs=len(counts),span=span,sectors=sum(counts))
    for key,values in errors.items():
        m[key+"_max_error"]=max(values)
    return data,m


def trial(root,pair,full):
    from .frame import programs
    from .signed_handoff import bind,schedules
    from .strips import N
    def events(folder):
        return json.loads((folder/"events.json").read_text())
    results,metrics={},{}
    def add(name,r,counts,layers,ref):
        markers=[0,*range(0x6201,0x6201+2*layers),0x62ff]
        x,m=compare(r,counts,markers,ref)
        results[name]=x
        metrics.update({name+"_"+k:v for k,v in m.items()})
    first=programs(root)[0][0]
    counts=[d[1] for d in first.layer.descriptors]
    for variant,data in events(pair).items():
        for mode in ("233","235"):
            r=data["traces"][mode]
            add(variant+"_"+mode,r,counts,1,r["history"])
    signed=events(full)
    for d,m,s,tr,layers in schedules(root,modes=("all",)):
        windows=bind(s,tr,layers,d)
        counts=[N]*len(s.pages)+[desc[1] for w in windows for desc in w.layer.descriptors]
        add(d,signed[d]["trace"],counts,len(windows),signed[d]["history"])
    metrics["captures"]=len(results)
    metrics["commands"]=sum(len(x["jobs"]) for x in results.values())
    return dict(metrics=metrics,results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--read",type=Path,help="JSON containing mode, initial_status, status, raw, sectors, markers")
    group.add_argument("--trial",nargs=3,type=Path,metavar=("ROOT","PAIR","FULL"))
    a=p.parse_args()
    value=direct(json.loads(a.read.read_text())) if a.read else trial(*(x.resolve() for x in a.trial))
    print(json.dumps(value,separators=(",",":")))
