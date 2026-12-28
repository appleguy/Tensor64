"""Bind the paired A12 attention exports to one unbroken Image C ring.

Recover the actual 555/611 placements from the published per-job service
endpoints. Require a unique match to the same donor and original byte map.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path

from .activation_score import check_trace
from .active_cut import admission, DONORS
from .frame import Window, files, render, execute
from .ledger import check, ticks
from .prep import e, prefetch
from .staged import NEW

POLICIES = ("probe4only611","budget611","cascade611","cascadehold611","fit611")


def recover(source, layer, row, endpoints):
    jobs, keys = [], []
    target = [at-row["reader"] for at in row["early_endpoints"]]
    bases = e.SOURCES[layer]["bases_by_key"]
    check(len(target)==len(source["early_jobs"]), "early command count changed")
    for j,(start,n,cart) in enumerate(source["early_jobs"]):
        eligible = [k for k,b in enumerate(bases) if b+611 == start+n and
                    e.POOL[0]<=cart<e.POOL[-1]+e.SLAB*512 and layer]
        choices = (n,n-e.TAIL) if eligible else (n,)
        matches = [size for size in choices if size>0 and
                   e.joined.raw_service(endpoints,jobs+[[start,size,cart]]) == target[:j+1]]
        check(len(matches)==1, "unresolved or ambiguous early boundary")
        if matches[0]!=n:
            key, = eligible
            keys.append(key)
        jobs.append([start,matches[0],cart])
    ranks = [r for r,k in enumerate(source["keys"]) if k in keys]
    return jobs,keys,ranks


def native(engine,source,i,release,jobs,ranks):
    owners = tuple(map(tuple,source["prefix_owners"]))
    depths = tuple(map(len,owners))
    down = e.DOWNS[i]
    cursor = source["first_early"]
    phase = e.p.splits(depths)[(cursor+len(jobs))%64]
    t,u,v,info = engine(down,depths,phase,0,(0,)*4,owners,0,0,tuple(ranks))
    bound=e.p.v6c.bind_staging(owners,release,tuple(ranks))
    result=e.broad.native_trace((t,u,v),info,down,e.SOURCES[i],source["keys"],depths,
                                cursor,jobs,owners,release=bound)
    return json.loads(json.dumps(dict(result,short_ranks=ranks)))


def programs(root, donors=DONORS, policies=POLICIES, *, folder=None):
    admission(root)
    def read(path):
        return json.loads(path.read_text())
    folder = folder or root/"attention/append/budget/replay/tails"
    with gzip.open(folder/"a12.json.gz","rt") as f:
        packed=json.load(f)["policies"]
    basis=[(src,prefetch.prefetch(src,row,t))
           for tag,_,src,row,t in prefetch.inputs(root,slots=True) if tag==NEW]
    setup=dict(stream_panel=read(root/"banks/active/score.json"),
               activation_panel=read(root/"early/folded/slots/prep/carry/activation/score.json"),
               signed_panel=read(root.parents[4]/"v6-weight-c128-20261227/reader/packet/active/score.json"))
    clock=dict(donors=e.p.STATE["donors"],range_ledger=e.p.STATE["range_ledger"],
               active=setup["stream_panel"]["clocks"],signed=setup["signed_panel"]["clocks"])
    media=e.joined.v6_discovery.inputs(root.parents[3])["media"]["r"]
    for donor in donors:
        endpoints=media[donor]["8"]
        key=e.KEY.format(donor)
        for policy in policies:
            decoded=packed[policy][donor]["decoded"]
            tr=e.joined.trace_export.export(decoded,key)
            tr.update(arm=key+"/"+policy,policy=policy)
            check(tr["reader"]=="a12" and tr["kv_mode"]=="t" and
                  decoded["hint_policy"]==policy, "different attention trace")
            if donor=="resident1":
                saved=read(folder/f"trace-a12-{policy}.json")
                check(all(saved[k]==tr[k] for k in ("id","step","layers","spans","ticks","arm")),
                      "saved export changed")
            prep,_=e.prep_plan(setup,policy)
            def moved(down):
                return replace(prep(down),normalized=0)
            engine={(r,hold):e.new_engine(clock,donor,True,r,moved if hold else prep)
                    for r,hold in (("taper888-fused",False),(NEW,False),(NEW,True))}
            windows=[]
            previous=cursor=0
            for i,((source,prior),row) in enumerate(zip(basis,tr["layers"],strict=True)):
                check(row["first_early"]==source["first_early"]==cursor, "ring changed")
                jobs,keys,ranks=recover(source,i,row,endpoints)
                hold=[x for x in tr["spans"] if x[3]==f"L{i} normalized input after short HEAD"]
                if hold:
                    check(policy in ("budget611","cascadehold611") and len(hold)==1 and
                          hold[0][1]-hold[0][0]==prep(e.DOWNS[i]).normalized,
                          "incorrect relocated preparation")
                release=NEW if i else "taper888-fused"
                src=native(engine[release,bool(hold)],source,i,release,jobs,ranks)
                src.update(short_keys=keys,moved=bool(hold))
                lay=prefetch.prefetch(src,row,tr,fallback_period=prior.period)
                start,=[a for a,b,units,label in tr["spans"] if label==f"L{i} list publication"]
                origin=ticks(int(row["expert"]-start))
                gates=check_trace(src,lay,origin,tr,policy,donor)
                gap=start-previous
                check(gap==int(gap) and gap>=0 and lay.cursor==prior.cursor and
                      lay.bundle==prior.bundle and len(lay.descriptors)==len(prior.descriptors),
                      "different physical demand")
                windows.append(Window(lay,src,origin,gates,ticks(int(gap))))
                previous=row["expert"]+src["pi"][-1]["joined"]
                cursor+=len(lay.descriptors)
            tail=tr["ticks"]-previous
            check(tail==int(tail) and tail>=0 and len(windows)==12,"incomplete step")
            yield donor,policy,windows,ticks(int(tail)),tr


def arguments(doc,reduce=False,policies=POLICIES):
    parser=argparse.ArgumentParser(description=doc)
    for name in ("root","build",*(("out",) if reduce else ())):
        parser.add_argument(name,type=Path)
    parser.add_argument("--donors",nargs="+",choices=DONORS,default=DONORS)
    parser.add_argument("--policies",nargs="+",choices=policies,default=policies)
    return parser.parse_args()


def run(args,generate,prefix=""):
    build=args.build.resolve()
    tasks=[]
    for donor,policy,windows,tail,_ in generate(args.root.resolve(),args.donors,args.policies):
        name=f"{prefix}{donor}_{policy}"
        text=render(windows,tail)
        source,_=files(build,name,11)
        if not source.exists():
            with source.open("x") as f:
                f.write(text)
        check(source.read_text()==text,"different workload")
        tasks.append((build,name,11))
    with ThreadPoolExecutor(max_workers=4) as pool:
        ok=list(pool.map(lambda x:execute(*x),tasks))
    check(all(ok),"invalid frame log")


def cli():
    run(arguments(__doc__),programs)


if __name__=="__main__":
    cli()
