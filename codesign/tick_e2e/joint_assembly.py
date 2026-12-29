"""Coalesce immutable source fragments at real shared consumers in joint_guest."""
from dataclasses import dataclass, replace
from .event_ir import Event
from .joint_residency import CatalogSpan, _distinct

@dataclass(frozen=True)
class Assembly:
    # Each load comprises consecutive fragment IDs. Parallel windows are
    # grouped as equal-width banks, one payload window per load.
    loads: tuple
    waits: tuple = ()    # (base event, request ID) requires that fragment's join

def groups(w):
    by_id={r.id:r for r in w.requests}
    loads=w.assembly.loads
    if not loads or tuple(k for load in loads for k in load)!=tuple(by_id) or not all(loads):
        raise ValueError("invalid assembly partition")
    result=[]
    for load in loads:
        users=by_id[load[0]].consumers
        if any(by_id[k].consumers!=users for k in load):
            raise ValueError("partial load consumer")
        if not result or result[-1][0]!=users:
            result.append((users,[]))
        result[-1][1].append(load)
    width=len(result[0][1])
    ram=w.grants["rdram"]
    seen=set()
    out=[]
    for users,chunk in result:
        ids=tuple(k for load in chunk for k in load)
        if len(chunk)!=width or seen.intersection(users):
            raise ValueError("requires disjoint equal-width consumer groups")
        seen.update(users)
        options={}
        for i in range(0,len(ram.windows)-width+1,width):
            addresses={}
            for j,load in enumerate(chunk):
                pos,hi=ram.windows[i+j]
                for k in load:
                    n=by_id[k].band.pi_bytes
                    if pos+n>hi or not ram.permits(pos,n):
                        break
                    addresses[k]=pos
                    pos+=n
            if len(addresses)==len(ids):
                options[i]=addresses
        if not options:
            raise ValueError("no bank fits complete assembly")
        out.append((ids,users,options))
    return out

def validate(w):
    keys={r.id for r in w.requests}
    events={e.id for e in w.model.graph.events}
    if (len(keys)>255 or w.pages or w.setup or w.policy.mode!="fixed" or
            set(w.policy.keep)!={("cart",r.band.id) for r in w.requests} or
            set(w.policy.keep)!={(r.space,r.band.id) for r in w.carry} or
            any(not r.join or r.sd is not None or not isinstance(r.band,CatalogSpan) for r in w.requests) or
            any(k not in events or key not in keys for k,key in w.assembly.waits)):
        raise ValueError("requires a joined immutable catalog")
    batches=groups(w)
    if not w.eligible<={ids[0] for ids,_,_ in batches[1:]}:
        raise ValueError("only first fragments can run ahead")
    if any(w.model.event_prices[u].value<=0 for _,users,_ in batches for u in users):
        raise ValueError("unpriced final consumer")

def bind(w,events,placed,transfers,ahead,choices):
    ts={t.id:t for t in transfers}
    def after(child,*deps):
        e=events[child]
        events[child]=replace(e,prerequisites=_distinct((*e.prerequisites,*deps)))
    last=None
    for keys,users,options in groups(w):
        key=keys[0]
        bank=min(options)
        early=False
        if choices is not None:
            bank,early=choices[key]
        elif ahead and last and key in w.eligible:
            bank=next((b for b in options if b!=last[0]),bank)
            early=bank!=last[0]
        if bank not in options or (early and (key not in w.eligible or not last or bank==last[0])):
            raise ValueError("invalid bank or prefetch")
        if last:
            _,prev,prior=last
            release=[ts[k].events["ram_release"] for k in prev]
            first=ts[key].events
            after(first["pi_issue"],ts[prev[-1]].events["ram_ready"])
            if early:
                after(prior[0],first["pi_issue"] + ".launch")
                after(first["pi_join"],*release)
            else:
                after(first["pi_issue"],*release)
        for i,k in enumerate(keys):
            t=ts[k]
            e=t.events
            a=options[bank][k]
            r=placed[t.ram]
            placed[t.ram]=replace(r,address=a,range=(a,a+r.size))
            if i:
                after(e["pi_issue"],ts[keys[i-1]].events["ram_ready"])
            # The incoming model prices one occupied bus interval and the
            # following gap. Expose launch as a zero-cost ordering point.
            launch=e["pi_issue"]+".launch"
            if launch in events:
                raise ValueError("duplicate launch")
            events[launch]=Event(launch,"controller.submit",events[e["pi_issue"]].prerequisites,
                                 (),w.model.identity)
            after(e["pi_issue"],launch)
            join=events[e["pi_join"]]
            events[join.id]=replace(join,resources=("pi","cart_bus"))
        last=bank,keys,users
    for k,key in w.assembly.waits:
        after(k,ts[key].events["ram_ready"])

def verify(w,p,rows):
    validate(w)
    slots={r.id:r for r in p.reservations}
    times=p.witness
    events={e.id:e for e in p.graph.events}
    ts={t.id:t for t in p.transfers}
    rs={r.id:r for r in w.requests}
    def check(ok):
        if not ok:
            raise ValueError("invalid assembly witness")
    def before(a,b):
        check(a in events[b].prerequisites and times[a].end<=times[b].start)
    for k,key in w.assembly.waits:
        before(ts[key].events["ram_ready"],k)
    for e in w.model.graph.events:
        for dep in e.prerequisites:
            before(dep,e.id)
        check(events[e.id].resources==e.resources)
        check(p.event_prices.get(e.id)==w.model.event_prices.get(e.id))
    last=None
    for keys,users,options in groups(w):
        actual={k:slots[ts[k].ram].address for k in keys}
        check(actual in options.values())
        for i,k in enumerate(keys):
            t=ts[k]
            e=t.events
            check(t.mode=="cart_hit" and t.consumers==users)
            pi,join,ready,release=(e[x] for x in ("pi_issue","pi_join","ram_ready","ram_release"))
            before(pi+".launch",pi)
            before(e["selection"],pi)
            before(rs[k].known_after,pi)
            before(pi,join)
            before(join,ready)
            check(p.event_prices[pi]==rs[k].pi and p.event_prices[join]==rs[k].join)
            check(all({"pi","cart_bus"}<=set(events[x].resources) for x in (pi,join)))
            for use in users:
                before(ready,use)
                before(use,release)
            if i:
                before(ts[keys[i-1]].events["ram_ready"],pi)
            elif last:
                prev,prior=last
                before(ts[prev[-1]].events["ram_ready"],pi)
                ahead=times[pi].start<times[prior[-1]].end
                if ahead:
                    before(pi+".launch",prior[0])
                    check(k in w.eligible and times[pi].start<=times[prior[0]].start)
                for old in prev:
                    before(ts[old].events["ram_release"],join if ahead else pi)
        last=keys,users
    check(len(rows)==4*len(ts) and not p.traffic.sd_bytes)
    check([i for i,op,_,_ in rows if op=="PI_ISSUE"]==list(range(len(ts))))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
