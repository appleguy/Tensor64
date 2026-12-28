"""Join the first signed readout directly to b01 step 1 without a cart reset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import shlex
import subprocess

from .activation_score import check_trace
from .active_cut import DONORS
from .frame import Window, backing, render
from .landing_frame import reserve
from .ledger import check, ticks
from .prefetch import e, prefetch
from . import strips


MODES=("phase","all")


def setup(root):
    """Use the existing selector, archive and measured engine on b01's first step only."""
    labels=[strips.POLICY+m for m in MODES]
    data,file=e.inputs(root,"a12",53715,labels,1,True,panel4=True,folded=True)
    opts=data["decode"]
    opts["projection_clock"]=e.projection.position.install(opts["projection_clock"],root,"t")
    with gzip.open(file,"rt") as fp:
        original=json.load(fp)
    check(original["route_source"]==data["path"] and
          original["release_variant"]=="d-prefix888-taper-v1" and
          tuple(original["position_index"][0])==("b01",1),"different packed archive")
    base={e.ARM.format(d):dict(rows=original["results"][e.ARM.format(d)]["rows"][:12])
          for d in DONORS}
    del original
    scored=e.v6_trace.read_trace(data.pop("routes"))[0][4,"free"]["b01"][:2]
    train=e.v6_trace.read_trace(data.pop("training"))[0][4,"matched"]
    check(len(train)==7 and "b01" not in train,"wrong training-only table")
    ranks={}
    for row in csv.DictReader(data.pop("forecast"),delimiter="\t"):
        if row["id"]=="b01" and int(row["step"])==1:
            tag=("b01",1,int(row["layer"]))
            ranks[tag]=tuple(map(int,row["predicted"].split(",")))
    indices={("b01",1,i):i for i in range(12)}
    check(indices.keys()==ranks.keys(),"missing first-step hints")
    admission=data.pop("retained")
    e.STATE=dict(data,scored={"b01":scored},archive=base,indices=indices,ranks=ranks,
                 selector=e.p.depth.Tables(list(train.values()),data["weights"]),
                 owner=e.allocation(admission["arena"]),admission=admission["results"])


def native(series,donor,tag,tr):
    policy,probe=e.configuration(tag)
    _,arm,mode=e.schedule_parts(tag)
    prep,_=e.prep_plan(e.STATE["decode"],policy)
    raw=e.visits(policy,donor,["b01"],probe,arm,mode)
    fill=raw["fills"]["b01"]
    check(all(json.loads(json.dumps(fill[k]))==series.plan[k] for k in
              ("cursor","start","groups","jobs","count","keys")),"inconsistent inheritance")
    cursor=fill["cursor"]
    for i,(src,row) in enumerate(zip(raw["trace"],tr["layers"],strict=True)):
        x=json.loads(json.dumps(src))
        check(x["first_early"]==cursor==row["first_early"] and
              all(x[k]==row[k] for k in ("keys","service_keys","service_to_logical",
                                         "logical_to_service","order_fee","order_selector")) and
              x["count"]==row["expert_end"]-row["expert"],"changed rank or ledger clock")
        cursor=x["first_demand"]+len(x["demand_jobs"])
        short=[]
        if i:
            bases=e.SOURCES[i]["bases_by_key"]
            for lba,n,cart in x["early_jobs"]:
                if e.POOL[0]<=cart<e.POOL[-1]+e.SLAB*512:
                    short.extend(k for k,start in enumerate(bases) if start+555==lba+n)
        x.update(short_keys=short,short_ranks=[r for r,k in enumerate(x["service_keys"]) if k in short],
                 moved=False,activation_enabled=prep(e.DOWNS[i]).activation_carry is not None)
        yield x


def schedules(root,donors=DONORS,modes=MODES):
    all_series=strips.programs(root)
    setup(root)
    folder=root/strips.FOLDER
    with gzip.open(folder/"a12.json.gz","rt") as f:
        packed=json.load(f)["policies"]
    for d in donors:
        for mode in modes:
            label=strips.POLICY+mode
            policy,probe=e.configuration(label)
            series=all_series["phase" if mode=="phase" else d+"_"+mode]
            decoded=packed[label][d]["decoded"]
            key=e.KEY.format(d)
            tr=e.joined.trace_export.export(decoded,key)
            tr.update(arm=key+"/"+label,policy=label)
            if d=="resident1":
                saved=json.loads((folder/f"trace-a12-{label}.json").read_text())
                check(all(saved[k]==tr[k] for k in ("id","step","layers","spans","ticks","arm")),
                      "different published trace")
            yield d,mode,series,tr,list(native(series,d,label,tr))


def bind(series,tr,layers,donor):
    cursor=series.plan["cursor"]
    result=[]
    previous=0
    for raw,row in zip(layers,tr["layers"],strict=True):
        i=len(result)
        start,=[int(a) for a,b,_,s in tr["spans"] if s==f"L{i} list publication"]
        layer=prefetch(raw,row,tr)
        origin=ticks(int(row["expert"]-start))
        gates=check_trace(raw,layer,origin,tr,tr["policy"],donor)
        check(layer.cursor==cursor and layer.number==i and start>=previous,
              "noncontiguous handoff")
        result.append(reserve(Window(layer,raw,origin,gates,ticks(start-previous)),previous,tr))
        previous=int(row["expert"]+raw["pi"][-1]["joined"])
        cursor+=len(layer.descriptors)
    check(len(result)==12 and sum(len(w.native["reserved"]) for w in result)==
          sum(units==["pi_owner"] for _,_,units,_ in tr["spans"]),
          "incomplete first step")
    return result


def homes(series,cold,hot):
    """Omit every newly filled byte from the initial SDRAM image."""
    size=strips.SECTOR*strips.N
    writes=[(addr,size,lba*512) for addr,lba,_ in series.pages]
    guard=[*series.reads,(0x3f00000,512*(series.plan["start"]%64))]
    for addr,n,_ in cold+hot+writes:
        check(all(addr+n<=base or base+length<=addr for base,length in guard),
              "strip or phase priming overlaps decode")
    check(all(addr+n<=base or base+length<=addr
              for addr,n,_ in cold for base,length,_ in writes),
          "permanent fill overlaps scratch")
    keep=[]
    for addr,n,src in hot:
        match=[(base,length,lba) for base,length,lba in writes
               if addr+n>base and base+length>addr]
        if not match:
            keep.append((addr,n,src))
        else:
            (base,length,lba),=match
            check(base<=addr<addr+n<=base+length and src==lba+addr-base,
                  "resident PI does not match entire fill")
    return cold,keep


def program(series,windows):
    cold,hot=backing([w.layer for w in windows])
    check(len(series.pages)+sum(len(w.layer.descriptors) for w in windows)<=528,
          "too many commands for card fixture")
    return render(windows,0,initial=homes(series,cold,hot))


def files(build,d,m):
    base=build/f"handoff_{d}_{m}"
    return [base.with_suffix("."+suffix) for suffix in ("head","frame","log")]


def run(build,case):
    d,m,series,tr,layers=case
    windows=bind(series,tr,layers,d)
    head,frame,log=files(build,d,m)
    for file,data in ((head,series.render()),(frame,program(series,windows))):
        if not file.exists():
            with file.open("x") as out:
                out.write(data)
        check(file.read_text()==data,"handoff input changed")
    line=shlex.join(["./Vtb_chip","+DIGEST=/dev/null","+LIMIT=300000000",
                     "+STRIPS="+head.name,"+HANDOFF="+frame.name])
    cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
         f"awk '/^LEDGER_OK$/ {{n++}} /^HANDOFF_OK$/ {{ok++}} "
         f"END {{exit !(n==12 && ok==1)}}' {log.name}")
    r=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",cmd])
    print(d,m,r.returncode,flush=True)
    return r.returncode==0


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    cases=list(schedules(args.root.resolve()))
    if args.run:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(lambda x:run(args.build.resolve(),x),cases))
        check(all(results),"handoff failed")
    else:
        for d,m,s,tr,layers in cases:
            print(d,m,program(s,bind(s,tr,layers,d)).splitlines()[0])


if __name__=="__main__":
    cli()
