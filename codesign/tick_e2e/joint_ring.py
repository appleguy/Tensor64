"""An optional ordered LIST backend for joint_guest. No device operations."""
from dataclasses import dataclass,replace
from .event_ir import Event, Lease
from .inventory import Quantity


@dataclass(frozen=True)
class Ring:
    aperture: tuple          # admitted scratch interval, excluding other owners
    descriptor: tuple        # separately admitted control space
    stride: int              # bytes per descriptor
    guard: int
    depth: int               # authorized limit (strictly smaller than modulus)
    setup: int
    poll: int
    shutdown: int            # includes settling exactly once
    shared_penalty: int      # incremental PI ticks while pipelining, sensitivity
    independent: bool        # backend SD may progress during payload PI
    first: int = 0           # absolute submit number in this open epoch
    close: bool = True
    prepare: int = 1  # WB+invalidate and PWD0 arm, separate from status

    split_pi: bool = False  # controller can free the page independently at join
    allow_single: bool = False  # permit a single-slot incumbent with two grants
    overlap_cost: int = 0   # extra service charged on each advanced PI

    managed: bool = False  # external session owns setup/close and resets the page cursor at a drain

    @property
    def modulo(self):
        return (self.descriptor[1]-self.descriptor[0])//self.stride

    def session(self,w):
        return (self.aperture,self.descriptor,self.stride,self.guard,self.independent,self.split_pi,
                w.grants["cart"],w.grants["rdram"])


def validate(w):
    r=w.ring
    g=w.grants["cart"]
    ram=w.grants["rdram"]
    if (type(r.managed)!=bool or (r.managed and (not r.split_pi or r.close))
            or type(r.split_pi)!=bool or type(r.allow_single)!=bool or type(r.overlap_cost)!=int or r.overlap_cost<0
            or len(ram.windows) not in ((1,2) if r.split_pi else (1,))
            or any(a<d and c<b for i,(a,b) in enumerate(ram.windows) for c,d in ram.windows[:i])
            or any(not ram.permits(a,x.band.pi_bytes) or a+x.band.pi_bytes>b
                   for a,b in ram.windows for x in w.requests)):
        raise ValueError("invalid PI capability or landing range")
    if (w.pages or w.assembly or w.carry or w.policy.mode!="fixed" or w.policy.keep
            or w.policy.groups or w.policy.fixed_addresses
            or not w.requests or type(r.independent)!=bool or type(r.close)!=bool
            or any(type(x)!=int or x<1 for x in (r.stride,r.depth,r.guard,r.setup,r.poll,r.shutdown,r.prepare))
            or type(r.first)!=int or r.first<0 or r.first+len(w.requests)>=2**32
            or type(r.shared_penalty)!=int or r.shared_penalty<0
            or not 0<=r.descriptor[0]<r.descriptor[1]<=2**32
            or r.descriptor[0]%r.stride or r.descriptor[1]%r.stride
            or r.depth>len(g.windows) or r.depth>=r.modulo
            or g.guard_before or g.guard_after
            or (not r.split_pi and w.eligible and w.eligible!=frozenset(x.id for x in w.requests[1:]))):
        raise ValueError("invalid rolling capability, queue length or session")
    if any(a<r.descriptor[1] and r.descriptor[0]<b for a,b in g.exclusions):
        raise ValueError("descriptor exclusion")
    seen=[r.descriptor,*g.exclusions]
    for a,b in g.windows:
        lo,hi=a-r.guard,b+r.guard
        if (not 0<=r.aperture[0]<=lo<hi<=r.aperture[1]<=2**32
                or not g.permits(a,b-a) or any(x<hi and lo<y for x,y in seen)):
            raise ValueError("guarded LIST page overlaps another owner")
        seen.append((lo,hi))
    for i,x in enumerate(w.requests):
        a,b=g.windows[(i if r.managed else r.first+i)%len(g.windows)]
        if (x.known_after not in w.known or x.band.pi_offset or x.band.pi_bytes!=x.band.sd_bytes or a+x.band.sd_bytes>b
                or not x.join or not x.sd or not x.pi or x.id not in w.setup
                or w.setup[x.id].value<=0):
            raise ValueError("invalid LIST request")


def select_issue(w, ordinals):
    """Bind an exact mask to the current template's legal predecessor edges."""
    if (w.ring is None or not w.ring.split_pi or not w.ring.independent
            or len(w.grants["rdram"].windows) != 2):
        raise ValueError("explicit rolling PI needs two independent landings")
    mask = frozenset(ordinals)
    if any(type(i) is not int or not 0 < i < len(w.requests)
           or w.requests[i].id not in w.eligible for i in mask):
        raise ValueError("rolling PI mask contains an ineligible ordinal")
    return replace(w, eligible=frozenset(w.requests[i].id for i in mask),
                   ring=replace(w.ring, allow_single=False)), mask


def advanced_ordinals(actions):
    """Decode issue lookahead from executable order, before prior handback."""
    released = set()
    advanced = set()
    for ordinal, op, _, _ in actions:
        if op == "RELEASE":
            released.add(ordinal)
        elif op == "PI_ISSUE" and ordinal and ordinal - 1 not in released:
            advanced.add(ordinal)
    return frozenset(advanced)


def bind(w,graph,events,prices,placed,ts,ahead):
    """FIFO SD service, software visibility at READY, page held until final USE."""
    validate(w)
    r=w.ring
    pages=w.grants["cart"].windows
    width=min(len(ts),r.depth if ahead or r.split_pi else 1)
    leases=list(graph.leases)
    scope=w.model.identity
    def charge(k,n):
        prices[k]=Quantity(n,"cp0_tick","model","conditional LIST control")
    def after(key,*deps):
        e=events[key]
        events[key]=replace(e,prerequisites=tuple(dict.fromkeys((*e.prerequisites,*deps))))
    def control(k,deps,n):
        if k in events:
            raise ValueError("duplicate LIST event")
        events[k]=Event(k,"list.control",deps,("cpu",),scope,k)
        charge(k,n)
    if not r.first and not r.managed:
        control(scope+".open",(ts[0].events["selection"],w.requests[0].known_after),r.setup)
    for i,t in enumerate(ts):
        e=t.events
        post=t.id+".post"
        seq=r.first+i
        page=(i if r.managed else seq)%len(pages)
        addr=pages[page][0]
        current=placed[t.cart]
        placed[t.cart]=replace(current,address=addr,range=(addr,addr+current.size))
        advance=False
        if r.split_pi:
            ram=w.grants["rdram"]
            dst=ram.windows[i%len(ram.windows)][0]
            slot=placed[t.ram]
            placed[t.ram]=replace(slot,address=dst,range=ram.bounds(dst,slot.size))
            after(e["cart_release"],e["ram_ready"])
            if i>=width:
                after(ts[i-width].consumers[0],post)
            if i:
                prev=ts[i-1]
                advance=ahead and len(ram.windows)==2 and t.id in w.eligible and r.independent
                if advance:
                    after(prev.consumers[0],t.id+".arm")
                    after(e["pi_join"],prev.events["ram_release"])
                else:
                    after(e["sd_ready"],prev.events["ram_release"])
        else:
            after(e["cart_release"],e["ram_release"],e["ram_ready"])
        if i:
            after(post,ts[i-1].id+".post")
            after(e["sd_issue"],ts[i-1].events["sd_issue"])
            after(e["sd_ready"],ts[i-1].events["cart_release"])
        elif not r.first and not r.managed:
            after(post,scope+".open")
        if i>=width:
            after(post,ts[i-width].events["cart_release"])
        # Prime to the admitted limit, then restore one credit after each release.
        after(e["sd_ready"],ts[min(i+width-1,len(ts)-1)].id+".post")
        ready=events[e["sd_ready"]]
        events[ready.id]=replace(ready,resources=("cpu",),service_ref=ready.id)
        charge(ready.id,r.poll)
        control(t.id+".arm",(ready.id,),r.prepare)
        after(e["pi_issue"],t.id+".arm")
        if width>1 and r.shared_penalty and i+1<len(ts):
            pi=e["pi_issue"]
            charge(pi,prices[pi].value+r.shared_penalty)
        if advance and r.overlap_cost:
            pi=e["pi_issue"]
            charge(pi,prices[pi].value+r.overlap_cost)
        for region,mod,release in (("page",len(pages),e["cart_release"]),
                                   ("descriptor",r.modulo,e["sd_ready"])):
            ordinal=i if r.managed and region=="page" else seq
            leases.append(Lease(f"{scope}.{region}.{ordinal%mod}",ordinal//mod,post,release))
            if i>=mod:
                after(post,ts[i-mod].events["cart_release" if region=="page" else "sd_ready"])
    if r.close:
        control(scope+".close",(ts[-1].events["cart_release"],ts[-1].events["ram_release"],w.boundary),r.shutdown)
        after(scope+".commit",scope+".close")
    return replace(graph,events=tuple(events.values()),leases=tuple(leases))


def alternatives(w,serial):
    """Additional bounded columns. Forecast a useful edge from the serial FIFO,
    then rebuild and verify the entire schedule. Never derive a success receipt.
    """
    ram=w.grants["rdram"]
    if len(ram.windows)!=2:
        return
    if w.ring.allow_single:
        one=replace(ram,windows=ram.windows[:1])
        yield "ONE",replace(w,grants={**w.grants,"rdram":one},eligible=frozenset())
    if not w.ring.independent:
        return
    time=serial.witness
    for tag,fraction in (("READY",0),("SHORT_WAIT",1)):
        keys=set()
        for prev,t in zip(serial.transfers,serial.transfers[1:]):
            if t.id not in w.eligible:
                continue
            start=time[prev.consumers[0]].start
            gap=time[prev.events["ram_release"]].end-start
            wait=max(0,time[t.events["sd_issue"]].end-start)
            service=serial.event_prices[t.events["pi_issue"]].value
            if wait<=fraction*min(service,gap) and w.ring.overlap_cost<gap:
                keys.add(t.id)
        if keys and keys!=w.eligible:
            yield tag,replace(w,eligible=frozenset(keys))


def verify(w,p,actions):
    """Check emitted order independently of the occupancy and schedule generator."""
    validate(w)
    r=w.ring
    g=w.grants["cart"]
    reservations={x.id:x for x in p.reservations}
    time=p.witness
    pages={}
    descriptors={}
    pi=None
    live={}
    advanced=set()
    ram=w.grants["rdram"]
    slots=1 if r.allow_single and not any(a[3] for a in actions) else len(ram.windows)
    joined=released=0
    posted=seen=used=0
    peak=0
    last=0
    scope=w.model.identity
    if p.decision!=scope or len(p.transfers)!=len(w.requests):
        raise ValueError("wrong LIST wave")
    def paid(key,n):
        if key not in time or time[key].end-time[key].start!=n:
            raise ValueError("unpriced LIST interval "+key)
    if (scope+".open" in time)!=(not r.first and not r.managed) or (scope+".close" in time)!=r.close:
        raise ValueError("missing session fence")
    if not r.first and not r.managed:
        paid(scope+".open",r.setup)
        if time[scope+".open"].start<time[w.requests[0].known_after].end:
            raise ValueError("session before admission")
        last=time[scope+".open"].end
    expected=set()
    for i,t in enumerate(p.transfers):
        seq=r.first+i
        e=t.events
        for region,n,release in (("descriptor",r.modulo,e["sd_ready"]),
                                  ("page",len(g.windows),e["cart_release"])):
            ordinal=i if r.managed and region=="page" else seq
            expected.add(Lease(f"{scope}.{region}.{ordinal%n}",ordinal//n,t.id+".post",release))
        if (t.mode!="fill" or t.band!=w.requests[i].band or t.id!=w.requests[i].id
                or t.consumers!=w.requests[i].consumers or
                time[e["cart_release"]].start<time[e["ram_ready" if r.split_pi else "ram_release"]].end or
                (i and time[e["sd_issue"]].start<time[p.transfers[i-1].events["sd_issue"]].end)):
            raise ValueError("wrong band, FIFO or lease")
        paid(t.id+".post",w.setup[t.id].value)
        paid(e["sd_issue"],w.requests[i].sd.value)
        paid(e["sd_ready"],r.poll)
        paid(t.id+".arm",r.prepare)
        paid(e["pi_join"],w.requests[i].join.value)
    if not expected.issubset(p.graph.leases):
        raise ValueError("wrong LIST generation")
    for i,op,c,d in actions:
        if not 0<=i<len(w.requests):
            raise ValueError("invalid LIST ordinal")
        t=p.transfers[i]
        seq=r.first+i
        k=seq%r.modulo
        e=t.events
        packet=(seq,t.band.id,t.band.lba,t.band.sd_sectors,c)
        if d!=i%slots or reservations[t.ram].address!=ram.windows[d][0] or c!=(i if r.managed else seq)%len(g.windows) or reservations[t.cart].address!=g.windows[c][0]:
            raise ValueError("wrong descriptor destination")
        if op=="SD_ISSUE":
            if pi is not None or i!=posted or c in pages or k in descriptors:
                raise ValueError("stale descriptor or occupied page")
            pages[c]=descriptors[k]=packet
            posted+=1
            peak=max(peak,len(pages))
            stamp=t.id+".post"
            if (time[stamp].start<time[w.requests[i].known_after].end or
                    time[stamp].end>time[e["sd_issue"]].start):
                raise ValueError("service before publication")
        elif op=="SD_READY":
            if live and (not r.split_pi or t.id not in w.eligible or d in live):
                raise ValueError("READY before owner or landing release")
            if (pi is not None or seen!=i or descriptors.pop(k,None)!=packet
                    or time[e["sd_issue"]].end>time[e["sd_ready"]].start):
                raise ValueError("unacknowledged status")
            seen+=1
            stamp=e["sd_ready"]
        elif op=="PI_ISSUE":
            if live:
                if (not r.split_pi or not r.independent or t.id not in w.eligible or
                        i!=released+1 or used!=released or d in live):
                    raise ValueError("unpermitted PI lookahead")
                advanced.add(i)
            if pi is not None or i!=joined or i>=seen:
                raise ValueError("premature PI")
            pi=packet
            stamp=e["pi_issue"]
            arm=time[t.id+".arm"]
            if arm.start<last or arm.end>time[stamp].start:
                raise ValueError("unprepared PI")
        elif op=="PI_JOIN_RESTORE":
            if pi!=packet:
                raise ValueError("PI identity")
            pi=None
            if live or joined!=i or released!=i:
                raise ValueError("join before prior handback")
            joined+=1
            live[d]=packet
            if r.split_pi and pages.pop(c,None)!=packet:
                raise ValueError("wrong source at join")
            stamp=e["pi_join"]
        elif op=="USE":
            if live.get(d)!=packet or used!=i:
                raise ValueError("consumer before join")
            stamp=t.consumers[0]
            used+=1
        elif op=="RELEASE":
            if live.pop(d,None)!=packet or used!=i+1 or (not r.split_pi and pages.pop(c,None)!=packet):
                raise ValueError("release without final consumer")
            released+=1
            stamp=e["ram_release"]
            if any(time[u].end>time[stamp].start for u in t.consumers):
                raise ValueError("release before final fold")
        else:
            raise ValueError("unexpected LIST opcode")
        if (op in ("SD_ISSUE","SD_READY","PI_ISSUE") or not r.split_pi and op!="RELEASE") and pages.get(c)!=packet:
            raise ValueError("stale page")
        if time[stamp].start<last:
            raise ValueError("overlapping host callbacks")
        last=time[stamp].start if op=="PI_ISSUE" else time[stamp].end
        if op=="RELEASE" and not r.split_pi:
            last=time[e["cart_release"]].end
    if (pages or descriptors or pi or live or not joined==released==posted==seen==used==len(w.requests)
            or peak>r.depth or peak>=r.modulo or (not r.split_pi and not w.eligible and peak>1)):
        raise ValueError("incomplete LIST handback")
    for i,t in enumerate(p.transfers):
        pi=t.events["pi_issue"]
        paid(pi,w.requests[i].pi.value+(r.shared_penalty if peak>1 and i+1<posted else 0)
             +(r.overlap_cost if i in advanced else 0))
    if r.close:
        key=scope+".close"
        paid(key,r.shutdown)
        if time[key].start<max(last,time[w.boundary].end) or time[key].end>time[scope+".commit"].start:
            raise ValueError("handoff before shutdown")
    return peak

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
