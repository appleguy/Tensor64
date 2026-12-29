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

    @property
    def modulo(self):
        return (self.descriptor[1]-self.descriptor[0])//self.stride

    def session(self,w):
        return (self.aperture,self.descriptor,self.stride,self.guard,self.independent,
                w.grants["cart"],w.grants["rdram"])


def validate(w):
    r=w.ring
    g=w.grants["cart"]
    if (w.pages or w.assembly or w.carry or w.policy.mode!="fixed" or w.policy.keep
            or w.policy.groups or w.policy.fixed_addresses or len(w.grants["rdram"].windows)!=1
            or not w.requests or type(r.independent)!=bool or type(r.close)!=bool
            or any(type(x)!=int or x<1 for x in (r.stride,r.depth,r.guard,r.setup,r.poll,r.shutdown,r.prepare))
            or type(r.first)!=int or r.first<0 or r.first+len(w.requests)>=2**32
            or type(r.shared_penalty)!=int or r.shared_penalty<0
            or not 0<=r.descriptor[0]<r.descriptor[1]<=2**32
            or r.descriptor[0]%r.stride or r.descriptor[1]%r.stride
            or r.depth>len(g.windows) or r.depth>=r.modulo
            or g.guard_before or g.guard_after
            or (w.eligible and w.eligible!=frozenset(x.id for x in w.requests[1:]))):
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
        a,b=g.windows[(r.first+i)%len(g.windows)]
        if (x.known_after not in w.known or x.band.pi_offset or x.band.pi_bytes!=x.band.sd_bytes or a+x.band.sd_bytes>b
                or not x.join or not x.sd or not x.pi or x.id not in w.setup
                or w.setup[x.id].value<=0):
            raise ValueError("invalid LIST request")


def bind(w,graph,events,prices,placed,ts,ahead):
    """FIFO SD service, software visibility at READY, page held until final USE."""
    validate(w)
    r=w.ring
    pages=w.grants["cart"].windows
    width=min(len(ts),r.depth if ahead else 1)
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
    if not r.first:
        control(scope+".open",(ts[0].events["selection"],w.requests[0].known_after),r.setup)
    for i,t in enumerate(ts):
        e=t.events
        post=t.id+".post"
        seq=r.first+i
        page=seq%len(pages)
        addr=pages[page][0]
        current=placed[t.cart]
        placed[t.cart]=replace(current,address=addr,range=(addr,addr+current.size))
        after(e["cart_release"],e["ram_release"],e["ram_ready"])
        if i:
            after(post,ts[i-1].id+".post")
            after(e["sd_issue"],ts[i-1].events["sd_issue"])
            after(e["sd_ready"],ts[i-1].events["cart_release"])
        elif not r.first:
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
        for region,mod,release in (("page",len(pages),e["cart_release"]),
                                   ("descriptor",r.modulo,e["sd_ready"])):
            leases.append(Lease(f"{scope}.{region}.{seq%mod}",seq//mod,post,release))
            if i>=mod:
                after(post,ts[i-mod].events["cart_release" if region=="page" else "sd_ready"])
    if r.close:
        control(scope+".close",(ts[-1].events["cart_release"],w.boundary),r.shutdown)
        after(scope+".commit",scope+".close")
    return replace(graph,events=tuple(events.values()),leases=tuple(leases))


def verify(w,p,actions):
    """Check emitted order independently of the occupancy and schedule generator."""
    validate(w)
    r=w.ring
    g=w.grants["cart"]
    reservations={x.id:x for x in p.reservations}
    time=p.witness
    pages={}
    descriptors={}
    pi=landing=None
    posted=seen=used=0
    peak=0
    last=0
    scope=w.model.identity
    if p.decision!=scope or len(p.transfers)!=len(w.requests):
        raise ValueError("wrong LIST wave")
    def paid(key,n):
        if key not in time or time[key].end-time[key].start!=n:
            raise ValueError("unpriced LIST interval "+key)
    if (scope+".open" in time)!=(not r.first) or (scope+".close" in time)!=r.close:
        raise ValueError("missing session fence")
    if not r.first:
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
            expected.add(Lease(f"{scope}.{region}.{seq%n}",seq//n,t.id+".post",release))
        if (t.mode!="fill" or t.band!=w.requests[i].band or t.id!=w.requests[i].id
                or t.consumers!=w.requests[i].consumers or
                time[e["cart_release"]].start<time[e["ram_release"]].end or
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
        if d or c!=seq%len(g.windows) or reservations[t.cart].address!=g.windows[c][0]:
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
            if (pi is not None or seen!=i or descriptors.pop(k,None)!=packet
                    or time[e["sd_issue"]].end>time[e["sd_ready"]].start):
                raise ValueError("unacknowledged status")
            seen+=1
            stamp=e["sd_ready"]
        elif op=="PI_ISSUE":
            if pi is not None or landing is not None or i!=used or i>=seen:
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
            landing=packet
            stamp=e["pi_join"]
        elif op=="USE":
            if pi is not None or landing!=packet or used!=i:
                raise ValueError("consumer before join")
            stamp=t.consumers[0]
            used+=1
        elif op=="RELEASE":
            if landing!=packet or used!=i+1 or pages.pop(c,None)!=packet:
                raise ValueError("release without final consumer")
            landing=None
            stamp=e["ram_release"]
            if any(time[u].end>time[stamp].start for u in t.consumers):
                raise ValueError("release before final fold")
        else:
            raise ValueError("unexpected LIST opcode")
        if op!="RELEASE" and pages.get(c)!=packet:
            raise ValueError("stale page")
        if time[stamp].start<last:
            raise ValueError("overlapping host callbacks")
        last=time[stamp].end
        if op=="RELEASE":
            last=time[e["cart_release"]].end
    if (pages or descriptors or pi or landing or not posted==seen==used==len(w.requests)
            or peak>r.depth or peak>=r.modulo or (not w.eligible and peak>1)):
        raise ValueError("incomplete LIST handback")
    for i,t in enumerate(p.transfers):
        pi=t.events["pi_issue"]
        paid(pi,w.requests[i].pi.value+(r.shared_penalty if peak>1 and i+1<posted else 0))
    if r.close:
        key=scope+".close"
        paid(key,r.shutdown)
        if time[key].start<max(last,time[w.boundary].end) or time[key].end>time[scope+".commit"].start:
            raise ValueError("handoff before shutdown")
    return peak

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
