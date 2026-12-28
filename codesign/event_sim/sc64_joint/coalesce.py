"""Coalesce adjacent 25+139 demand sectors without Image C continuation.

The physical operation is an ordinary 164-sector descriptor replacing
two jobs in the same TAIL publication. Keep the launch budgets and all
guest work. Only ring phase, card startup charge and HEAD numbering move.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from .. import v6_packed_replay as p
from .ledger import check, run_layer
from .staged import BASE, NEW, bind_cases, pack

MODES = ("tariff","matched","wire")


def tariff(dat, sectors):
    """Apply the native donor's first-job sector adjustment, in Count."""
    amount = max(1,dat-round((p.K144[0]-sectors)*p.SECTOR/p.RATE))
    return round((amount*1000/46.875-22030-(sectors-1)*20940)/20)


def startup(mode, first, second, dat):
    # The fixture charges 22,030 ns for the initial sector, 20,940 ns
    # for each additional sector, and 20 ns for one card latency clock.
    check(tariff(dat,25)==first, "wrong rank or donor")
    if mode=="tariff":
        return tariff(dat,164)
    if mode=="matched":
        return first+second+round((22030-20940)/20)
    check(mode=="wire", "unknown price")
    return first


def merge(layer,cursor,mode,donor):
    posts = [a for a in layer.actions if a[0]==0]
    check(len(posts) == 8 and layer.early == 8 and cursor <= layer.cursor, "wrong publication ABI")
    jobs, removed, mapped = [], [], {0:0}
    for i, (a,n,s,t) in enumerate(layer.descriptors):
        if i in removed:
            mapped[i+1] = len(jobs)
            continue
        if n==25 and a==pack.SCRATCH+611*512:
            b,m,u,v = layer.descriptors[i+1]
            check((b,u)==(a+512*n,s+n), "non-contiguous source or cart")
            if m==139:
                pub, = [j for j,x in enumerate(posts) if x[1]<=i<x[1]+x[5]]
                check(pub in (1,2,4) and i==posts[pub][1] and posts[pub][5]>=2,
                      "not a common A-C publication")
                rank = {1:0,2:1,4:2}[pub]
                check(n+m<=256, "exceeds list maximum")
                t = startup(mode,t,v,donor.dat[rank*10])
                check(1<=t<=100000, "invalid startup")
                removed.append(i+1)
                n += m
            else:
                check(m==252, "unrecognized next job")
        jobs.append((a,n,s,t))
        if i+1 not in removed:
            mapped[i+1]=len(jobs)

    def head(index):
        check(index in mapped, "live consumer of removed HEAD")
        return mapped[index]

    actions = []
    for k,j,g,span,need,m,q,*fences in layer.actions:
        if k==0:
            m = head(j+m)-head(j)
            j = head(j)
            check(m>0,"empty post")
        actions.append((k,j,g,span,head(need),m,q,*fences))
    pieces = tuple((a,n,head(need),*rest) for a,n,need,*rest in layer.fragments)
    check(sum(x[1] for x in jobs)==sum(x[1] for x in layer.descriptors) and
          len(jobs)+len(removed)==len(layer.descriptors), "changed SD coverage")
    return replace(layer,cursor=cursor,actions=tuple(actions),descriptors=tuple(jobs),
                   fragments=pieces),tuple(removed)


def plans(root):
    tasks = bind_cases(root,(BASE,NEW))
    donor=next(s for x in p.STATE["donors"] if (s:=p.trial.idle.prices(x,"phase")[0]).name=="resident1")
    for mode in MODES:
        cursor = 0
        for i in range(12):
            control,duration = tasks[(NEW if i else BASE),i]
            layer, removed = merge(control,cursor,mode,donor)
            check(bool(i)==bool(removed) and (i or control==layer),"changed common first layer")
            cursor += len(layer.descriptors)
            if i:
                yield mode,i,layer,control,removed,duration


def job(build,mode,layer):
    return build, "merge164_"+mode, layer, "off"


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","build"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cases=list(plans(args.root.resolve()))
    work=[job(args.build.resolve(),mode,layer) for mode,_,layer,*_ in cases]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(lambda a: run_layer(*a),work))
    check(all(ok),"coalesced case failed")


if __name__=="__main__":
    cli()
