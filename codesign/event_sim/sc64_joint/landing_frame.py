"""Replay Q0 during preceding compute and one reserved PI read during W8."""
from dataclasses import replace

from . import budget_frame as budget
from .active_cut import DONORS
from .frame import render
from .ledger import check, ticks
from .prep import e, prefetch


POLICIES=("fit611","ring611","value611","ringvalue611","ringpart611","ringquery611")
PREFIX="land_"


def reserve(w,previous,tr):
    """Recover actual reserved reads from the interval before this list.

    Charge non-PI work once. The next action may start only after the
    nominal host interval and the final wire beat with its readback cost.
    """
    layer=w.layer
    i=layer.number
    row=tr["layers"][i]
    post,=[int(a) for a,b,_,s in tr["spans"] if s==f"L{i} list publication"]
    check(ticks(post-previous)==w.quiet,"wrong time before TAIL")
    q0=[(int(a),int(b)) for a,b,r,label in tr["spans"] if r==["pi_owner"] and
        previous<=a<post and label=="Preload Q0 in last consumer"]
    landing=prefetch.landing(tr,i)
    held=[]
    if q0:
        (start,finish),=q0
        q,band,pieces=e.projection.parts(i)[0]
        (addr,size),=pieces
        first,transfer,join=[(int(a),int(b)) for a,b,roles,text in tr["spans"]
                             if text.startswith("L0 Q0 part 1/1 ") and "pi" in roles]
        lead,tail=first[1]-first[0],join[1]-join[0]
        deadline=int(tr["layers"][i-1]["expert_end"])
        fee,=[(a,b) for a,b,_,s in tr["spans"] if s==f"L{i-1} terminal issue and join fee"]
        check(i>0 and (q,band)==("q",0) and start<finish<=deadline and
              finish-start==lead+transfer[1]-transfer[0]+tail and
              fee==(deadline,deadline+lead+tail),"changed Q0 preissue budget")
        held.append(dict(role="q0",start=start,end=deadline,lead=lead,tail=tail,
                         addr=addr,size=size,nominal=finish))
    if landing:
        a,b,role,band,addr,size=landing
        key="u" if role=="v" and size!=e.projection.V8 else role
        expected=e.projection.landing_part(i,e.projection.mapping(),key)
        check(expected==(role,band,addr,size) and a==row["start"] and b==post,
              "wrong W8 physical reservation")
        times=[(int(x),int(y),s) for x,y,_,s in tr["spans"] if
               s.startswith(f"L{i} W8 prefetch only · ")]
        check(times[0][0]==a and times[-1][1]==b and
              times[0][2].endswith("body PI length write") and
              times[-2][2].endswith("PI status through idle") and
              times[-1][2].endswith("PI clear and leave") and
              all(x[1]==y[0] for x,y in zip(times,times[1:])),"incomplete W8 brackets")
        held.append(dict(role=key,start=int(a),end=int(b),lead=times[0][1]-int(a),
                         tail=int(b)-times[-2][0],addr=addr,size=size,nominal=int(b)))
    body=[(p[0],p[1]) for p in layer.fragments if p[4]==4]
    expected=[p for _,_,pieces in e.projection.parts(i) for p in pieces]
    check(sorted(body+[(x["addr"],x["size"]) for x in held])==sorted(expected)
          and sum(n for a,n in expected)==e.projection.LAYER,
          "missing or duplicated projection fragment")
    native=dict(w.native,reserved=held)
    if not held:
        return replace(w,native=native)
    start=held[0]["start"]
    check(start>=previous,"reserved PI overlaps preceding ACK")
    def t(at):
        return ticks(at-start)
    actions,fragments,reference=[],[],[]
    last=0
    for j,r in enumerate(held):
        a,b=t(r["start"]),t(r["end"])
        check(last<=a<b<=t(post),"overlapping reservations")
        lead=t(r["start"]+r["lead"])-a
        tail=b-t(r["end"]-r["tail"])
        actions.append((3,j,a-last,b-a,0,lead,tail,0,0,0,0))
        fragments.append((r["addr"],r["size"],0,r["addr"],4,0,0,1))
        reference.append((a,b))
        last=b
    shift=t(post)
    count=len(held)
    for j,(kind,item,gap,*rest) in enumerate(layer.actions):
        if kind==3:
            item+=count
        if not j:
            check((kind,item,gap)==(0,0,0),"missing list at entry")
            gap=shift-last
        actions.append((kind,item,gap,*rest))
    reference.extend((a+shift,b+shift) for a,b in layer.reference)
    gates={r:dict(g,action=g["action"]+count) for r,g in w.gates.items()}
    bound=replace(layer,actions=tuple(actions),reference=tuple(reference),
                  fragments=tuple(fragments)+layer.fragments)
    return replace(w,layer=bound,origin=w.origin+shift,native=native,gates=gates,
                   quiet=ticks(start-previous))


def programs(root,donors=DONORS,policies=POLICIES):
    folder=root/"attention/append/landing/replay"
    compare="ringvalue611" in policies
    saved={}
    for d,tag,windows,tail,tr in budget.programs(root,donors,
            (*policies,"refit611") if compare else policies,folder=folder):
        previous=0
        result=[]
        for w,row in zip(windows,tr["layers"],strict=True):
            result.append(reserve(w,previous,tr))
            previous=int(row["expert"]+w.native["pi"][-1]["joined"])
        check(sum(len(w.native["reserved"]) for w in result)==
              sum(units==["pi_owner"] for _,_,units,_ in tr["spans"]),
              "unclaimed PI ownership")
        if tag=="refit611":
            check((render(result,tail),tr["ticks"])==saved[d],"refit differs on this position")
            continue
        if tag=="ringvalue611":
            saved[d]=render(result,tail),tr["ticks"]
        yield d,tag,result,tail,tr


def cli():
    budget.run(budget.arguments(__doc__,policies=POLICIES),programs,PREFIX)


if __name__=="__main__":
    cli()
