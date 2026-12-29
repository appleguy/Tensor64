"""Optional guarded rotating scratch pages for ordered Tick bypass fills."""
from dataclasses import dataclass, replace
from codesign.tick_e2e.event_ir import Event, Lease
from codesign.tick_e2e.inventory import Quantity

@dataclass(frozen=True)
class Pages:
    aperture: tuple
    guard: int
    detached: bool = False
    startup: int = 0
    extra: int = 0

def validate(w):
    p=w.pages
    g=w.grants["cart"]
    if (type(p.detached)!=bool or type(p.guard)!=int or p.guard<=0 or
            any(type(t)!=int or t<0 for t in (p.startup,p.extra)) or
            len(g.windows)!=2 or len(w.grants["rdram"].windows)!=1 or
            w.carry or w.policy.mode!="fixed" or w.policy.keep or w.policy.groups or
            w.eligible!=frozenset(r.id for r in w.requests[1:])):
        raise ValueError("requires ordered two-page scratch bypass")
    occupied=list(g.exclusions)
    for lo,hi in g.windows:
        start,end=lo-p.guard,hi+p.guard
        if (not 0<=p.aperture[0]<=start<end<=p.aperture[1]<=2**32 or
                not g.permits(lo,hi-lo) or
                any(start<b and a<end for a,b in occupied)):
            raise ValueError("guarded page collision")
        occupied.append((start,end))
    for i,r in enumerate(w.requests):
        lo,hi=g.windows[i%2]
        if r.id not in w.setup or w.setup[r.id].value<=0:
            raise ValueError("need a priced, nonzero controller submit")
        if r.band.sd_bytes>hi-lo or r.band.pi_offset or r.band.pi_bytes!=r.band.sd_bytes:
            raise ValueError("invalid padded page binding")

def bind(w,graph,events,prices,placed,transfers,advance):
    """Full-page lease begins at post. Narrower payload lease begins at DMA."""
    validate(w)
    if advance and not w.pages.detached:
        raise ValueError("detached READY unsupported")
    leases=list(graph.leases)
    def after(key,dep):
        e=events[key]
        events[key]=replace(e,prerequisites=tuple(dict.fromkeys((*e.prerequisites,dep))))
    for i,t in enumerate(transfers):
        e=t.events
        addr=w.grants["cart"].windows[i%2][0]
        cart=placed[t.cart]
        placed[t.cart]=replace(cart,address=addr,range=(addr,addr+cart.size))
        post=t.id+".post"
        release=e["cart_release"]
        after(release,e["ram_ready"])
        after(release,e["ram_release"])
        leases.append(Lease(w.model.identity+".page"+str(i%2),i//2,post,release))
        if i>=2:
            after(post,transfers[i-2].events["cart_release"])
        if not i:
            continue
        prev=transfers[i-1].events
        sd=e["sd_issue"]
        if advance:
            # Prior READY is detached. Select and submit entirely in boot mode.
            item=events[post]
            events[post]=replace(item,prerequisites=tuple(
                prev["sd_ready"] if k==prev["ram_ready"] else k for k in item.prerequisites))
            after(prev["pi_issue"],post)
            prices[post]=Quantity(prices[post].value+w.pages.extra,"cp0_tick","model",
                                  "submit plus differential cost")
        # Only the independently progressing prefix can be hidden. Retain
        # the rest, including any excess startup, after the PI restore fence.
        prefix=min(w.pages.startup,w.requests[i-1].pi.value,prices[sd].value-1)
        start=t.id+".startup"
        if start in events:
            raise ValueError("duplicate startup")
        events[start]=Event(start,"sd.startup",(post,),("sd",) if prefix else (),
                            w.model.identity,start if prefix else None)
        if prefix:
            prices[start]=Quantity(prefix,"cp0_tick","model","independent prefix sensitivity")
            prices[sd]=Quantity(prices[sd].value-prefix,"cp0_tick","model","gated SD remainder")
        after(sd,start)
        after(sd,prev["ram_ready"])
    return replace(graph,leases=tuple(leases),events=tuple(events.values()))

def verify(w,plan):
    """In addition to shared Tick placement, verify action-level custody."""
    validate(w)
    by_id={e.id:e for e in plan.graph.events}
    slots={r.id:r for r in plan.reservations}
    times=plan.witness
    def need(ok):
        if not ok:
            raise ValueError("invalid guarded page handoff")
    def edge(child,parent):
        need(parent in by_id[child].prerequisites and times[parent].end<=times[child].start)
    need(len(w.requests)==len(plan.transfers))
    for i,t in enumerate(plan.transfers):
        r=w.requests[i]
        post=t.id+".post"
        e=t.events
        need(t.mode=="fill" and t.id==r.id and t.band==r.band and t.consumers==r.consumers)
        sd,ready,pi,join,restore=(e[k] for k in ("sd_issue","sd_ready","pi_issue","pi_join","ram_ready"))
        need(slots[t.cart].address==w.grants["cart"].windows[i%2][0])
        need(Lease(w.model.identity+".page"+str(i%2),i//2,post,e["cart_release"]) in plan.graph.leases)
        need({"sd","cart_bus"}<=set(by_id[sd].resources))
        need({"pi","cart_bus"}<=set(by_id[pi].resources))
        need("cpu" in by_id[post].resources)
        need(times[pi].end-times[pi].start==r.pi.value)
        need(times[join].end-times[join].start==(r.join.value if r.join else 0))
        edge(post,r.known_after)
        edge(post,e["selection"])
        edge(sd,post)
        edge(ready,sd)
        edge(pi,ready)
        edge(join,pi)
        edge(restore,join)
        edge(e["cart_release"],restore)
        edge(e["cart_release"],e["ram_release"])
        for use in t.consumers:
            edge(use,restore)
            edge(e["ram_release"],use)
        if i>=2:
            edge(post,plan.transfers[i-2].events["cart_release"])
        cost=w.setup[t.id].value
        expected=r.sd.value
        if i:
            last=plan.transfers[i-1]
            prev=last.events
            start=t.id+".startup"
            edge(start,post)
            edge(sd,start)
            edge(sd,prev["ram_ready"])
            edge(ready,prev["ram_release"])
            edge(last.consumers[0],post)
            prefix=min(w.pages.startup,w.requests[i-1].pi.value,r.sd.value-1)
            need(by_id[start].operation=="sd.startup")
            need(by_id[start].resources==(("sd",) if prefix else ()))
            need(times[start].end-times[start].start==prefix)
            expected-=prefix
            if times[post].start<times[prev["ram_ready"]].end:
                need(w.pages.detached)
                edge(post,prev["sd_ready"])
                edge(prev["pi_issue"],post)
                cost+=w.pages.extra
            else:
                edge(post,prev["ram_ready"])
        need(times[post].end-times[post].start==cost)
        need(times[sd].end-times[sd].start==expected)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
