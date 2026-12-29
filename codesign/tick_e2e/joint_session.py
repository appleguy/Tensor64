"""Opt-in drained LIST lifetime. No route selection or device authorization."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Lifetime:
    ring: object                   # stable controller configuration
    cart: object                   # exact rolling payload grant
    scratch: tuple                 # one ordinary DMA envelope, outer guards excluded
    refresh_after: int             # refresh opportunities are runtime tests
    expiry: int                    # explicit model limit, never a mode receipt
    singleton_delta: int = 0       # incremental exposed costs vs fixed read
    boundary_delta: int = 0
    refresh_delta: int = 0
    open_at: int = 0               # explicit admitted stage boundary

    def __post_init__(self):
        r=self.ring
        a,b=self.scratch
        if (not r.split_pi or r.managed or r.first or not r.close or
                not 0<self.refresh_after<self.expiry or
                any(type(x)!=int or x<0 for x in (self.singleton_delta,self.boundary_delta,
                    self.refresh_delta,self.refresh_after,self.expiry,self.open_at)) or
                min(r.guard,r.depth,r.stride,r.setup,r.shutdown)<1 or
                not 0<r.depth<=len(self.cart.windows) or r.depth>=r.modulo or
                r.descriptor[0]%r.stride or r.descriptor[1]%r.stride or
                not r.aperture[0]<=a<b<=r.aperture[1] or
                self.cart.guard_before or self.cart.guard_after):
            raise ValueError("unsupported drained session")
        areas=[r.descriptor]
        for x,y in self.cart.windows:
            if not r.aperture[0]<=x-r.guard<x<y<y+r.guard<=r.aperture[1] or not self.cart.permits(x,y-x):
                raise ValueError("invalid rolling storage")
            areas.append((x-r.guard,y+r.guard))
        for i,(x,y) in enumerate(areas):
            if (not 0<=x<y<=2**32 or any(x<d and c<y for c,d in areas[:i]+list(self.cart.exclusions))
                    or any(x<d and c<y for c,d in ((a-r.guard,a),(b,b+r.guard)))):
                raise ValueError("guard or control alias")
        if any(a-r.guard<y and x<b+r.guard for x,y in (r.descriptor,*self.cart.exclusions)):
            raise ValueError("scratch descriptor alias")

    def admits(self,step,w,held):
        r=self.ring
        lo,hi=self.scratch
        reserved=(r.descriptor,(lo-r.guard,hi+r.guard),
                  *((a-r.guard,b+r.guard) for a,b in self.cart.windows))
        blocked=[(x,y) for x,y,*_ in held]
        blocked.extend((x,y) for k,x,y in step.exclusions if k=="cart")
        blocked.extend((c.address,c.address+max(c.band.sd_bytes,c.band.pi_bytes)) for c in w.carry)
        if any(a<y and x<b for a,b in reserved for x,y in blocked):
            raise ValueError("active LIST intersects held storage")
        if w.ring:
            if (w.grants["cart"]!=self.cart or step.wave.ring!=r or
                    replace(w.ring,first=0,close=True,managed=False)!=r or
                    not w.ring.managed or w.ring.close):
                raise ValueError("controller identity mismatch")
        elif step.fixed_home:
            if (len(w.requests)!=1 or w.grants["cart"].windows!=(self.scratch,) or
                    not 0<w.requests[0].band.sd_bytes<=hi-lo):
                raise ValueError("unbound singleton")
        elif not w.carry:
            raise ValueError("missing acknowledged source")


@dataclass(frozen=True)
class Edge:
    kind: str
    first: int
    posted: int
    renew: tuple
    guards: tuple
    before: int
    after: int
    shutdown: int


def advance(life,step,w,p,opened,start,duration,last,held):
    """One already drained transition. Control deltas are serialized at cuts."""
    life.admits(step,w,held)
    first,refresh=opened[1:] if opened else (0,start)
    if opened and opened[0]!=life or w.ring and w.ring.first!=first:
        raise ValueError("wrong absolute descriptor")
    kind="rolling" if w.ring else "singleton" if step.fixed_home else "resident"
    count=len(w.requests) if kind!="resident" else 0
    if p.traffic.sd_calls!=count or first+count>=2**32:
        raise ValueError("wrong ticket count or overflow")
    before=0 if opened else life.ring.setup
    if not w.ring:
        before+=len(w.requests)*life.boundary_delta
    guards=()
    if step.fixed_home:
        before+=life.singleton_delta
        a=life.scratch[0]
        b=a+w.requests[0].band.sd_bytes
        g=life.ring.guard
        guards=tuple(x for lo,hi in life.cart.windows for x in (lo-g,hi) if a<=x and x+g<=b)
        if any(a<x+g and x<b and x not in guards for lo,hi in life.cart.windows for x in (lo-g,hi)):
            raise ValueError("partial guard replacement")
    renew=[]
    for t in p.transfers:
        now=start+before+p.witness[t.id+".post"].start
        if now-refresh>=life.expiry:
            raise ValueError("lost controller mode")
        if now-refresh>=life.refresh_after:
            renew.append(now)
            refresh=now
    after=len(renew)*life.refresh_delta
    if start+before+duration+after-refresh>=life.expiry:
        raise ValueError("unserviced watchdog interval")
    edge=Edge(kind,first,first+count,tuple(renew),guards,before,after,life.ring.shutdown if last else 0)
    return edge,(() if last else (life,edge.posted,refresh))


def replay(life,step,w,p,edge,posted,refresh,start,last,held):
    """Reconstruct tickets and cut prices from verified transfers and event stamps."""
    life.admits(step,w,held)
    r=life.ring
    kind="singleton" if step.fixed_home else "rolling" if w.ring else "resident"
    if edge.kind!=kind or edge.first!=posted or w.ring and w.ring.first!=posted:
        raise ValueError("session prefix differs")
    lead=r.setup if refresh is None else 0
    if refresh is None:
        refresh=start
    if not w.ring:
        lead+=life.boundary_delta*len(p.transfers)
    if step.fixed_home:
        lead+=life.singleton_delta
    if edge.before!=lead or edge.shutdown!=(r.shutdown if last else 0):
        raise ValueError("incorrect open, switch or shutdown price")
    stamps=[]
    guards=[]
    for t in p.transfers:
        times=p.witness
        e=t.events
        point=times[t.id+".post"].start+start+lead
        if point-refresh>=life.expiry:
            raise ValueError("expired mode")
        if point-refresh>=life.refresh_after:
            stamps.append(point)
            refresh=point
        if kind!="resident":
            if times[e["sd_ready"]].end>times[e["pi_issue"]].start:
                raise ValueError("unobserved source")
            posted+=1
        if kind=="singleton":
            src,=(x for x in p.reservations if x.id==t.cart)
            if src.address!=life.scratch[0] or src.size!=t.band.sd_bytes:
                raise ValueError("wrong singleton extent")
            for lo,hi in life.cart.windows:
                for a in (lo-r.guard,hi):
                    if a<src.address+src.size and src.address<a+r.guard:
                        if a<src.address or a+r.guard>src.address+src.size:
                            raise ValueError("torn guard word")
                        guards.append(a)
        join=times[e["pi_join"]]
        release=times[e["ram_release"]]
        if (join.end>min(times[k].start for k in t.consumers) or
                max(times[k].end for k in t.consumers)>release.start or release.end>p.result.makespan):
            raise ValueError("undrained destination")
    end=start+lead+p.result.makespan+sum(f.duration for f in step.after)+edge.after
    if (edge.guards!=tuple(guards) or edge.posted!=posted or posted>=2**32 or
            tuple(stamps)!=edge.renew or edge.after!=len(stamps)*life.refresh_delta or
            end-refresh>=life.expiry):
        raise ValueError("inconsistent drain, guards, or watchdog")
    return posted,refresh

def permissions(result):
    """Lower a checked complete epoch to the two existing reader capabilities."""
    waves=[w for w,_,_ in result.waves if w.ring]
    if not waves or result.state.session:
        raise ValueError("missing ring or handback")
    widths={w.ring.depth for w in waves}
    if len(widths)!=1:
        raise ValueError("changed page budget")
    edges=result.state.drains
    if edges and (len(edges)!=len(result.waves) or not edges[-1].shutdown or
                  not all(w.ring.managed for w in waves)):
        raise ValueError("reader cannot switch lifetime mid-invocation")
    if not edges and any(w.ring.managed for w in waves):
        raise ValueError("missing drain ledger")
    return dict(lifetime="handback" if edges else "batch",
                ordinary="singleton" if edges else "direct",
                bypass="rolling",credits=widths.pop(),hint=False,switch="drained")

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
