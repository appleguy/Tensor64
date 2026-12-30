"""Replay one selected horizon without the optimizer's incremental state."""
from dataclasses import replace
from .precision_check import check
from .joint_guest import emit
from . import joint_session as js


def verify(stages,result,prefix=None,*,lifetimes=(None,)):
    state=result.state
    rows=result.audit["rows"]
    selected=rows[result.audit["index"]]
    choice=selected.get("lifetime",0)
    if not 0<=choice<len(lifetimes) or prefix and prefix.session:
        raise ValueError("unexpected lifetime or open prefix")
    policy=lifetimes[choice]
    if policy and policy.open_at>=len(result.waves):
        raise ValueError("absent session open")
    prior=prefix.drains if prefix else ()
    if state.drains[:len(prior)]!=prior or len(state.drains)!=len(prior)+(len(result.waves)-policy.open_at if policy else 0):
        raise ValueError("incorrect session record count")
    edges=iter(state.drains[len(prior):])
    posted,refresh=0,None
    offset=prefix.elapsed if prefix else 0
    accesses=list(prefix.tape) if prefix else []
    preparation=prefix.preparation if prefix else ()
    active=list(prefix.pending) if prefix else []
    sources=list(prefix.catalog) if prefix else []
    pages=dict(prefix.pages) if prefix else {}
    if prefix and (prefix.layout!=state.layout or prefix.image!=state.image):
        raise ValueError("relinked across acknowledgement")
    session=None
    epochs=[]
    for step,(w,p,d),early in zip(stages,result.waves,selected["issues"],strict=True):
        life=policy if policy and len(epochs)>=policy.open_at else None
        if life and session:
            raise ValueError("undrained preceding batch")
        windows=tuple(w.grants["rdram"].windows)
        if step.fixed_home:
            h,=(h for h in step.homes if h.name==step.fixed_home)
            (a,b),=windows
            if (windows!=tuple(step.wave.grants["rdram"].windows) or h.space!="rdram" or h.kind!="data"
                    or not h.choices[0]<=a<b<=h.choices[0]+h.size or w.carry or p.next_carry
                    or any(a<y and x<b for x,y in state.layout) or w.eligible or early or session
                    or w.ring or p.traffic.sd_calls!=len(w.requests)):
                raise ValueError("changed staging home")
            for lo,hi in w.grants["cart"].windows:
                if (any(lo<y and x<hi for x,y,*_ in sources) or
                        any(lo<y and x<hi for space,x,y in step.exclusions if space=="cart")):
                    raise ValueError("staging source conflict")
        elif windows!=state.layout:
            raise ValueError("changed link")
        if ((early and not step.allow_early) or state.layout not in [tuple(y) for _,y in step.precision.layouts]
                or w.requests!=step.wave.requests or w.carry!=step.wave.carry
                or w.grants["cart"]!=step.wave.grants["cart"]
                or w.eligible!=(step.wave.eligible if early else frozenset())
                or emit(w,p)!=d["actions"] or (p.traffic.sd_calls and not w.ring and not step.fixed_home)):
            raise ValueError("changed action, route, or grant")
        if w.ring:
            if (not step.wave.ring or w.ring.managed!=(life is not None)
                    or w.ring.first!=(posted if life else session[1] if session else 0)
                    or replace(w.ring,first=0,close=True,managed=False)!=step.wave.ring
                    or (not life and not step.continue_after and not w.ring.close)
                    or (session and w.ring.session(w)!=session[0])
                    or p.traffic.sd_calls!=len(w.requests)
                    or w.setup!=step.wave.setup):
                raise ValueError("changed session or controller")
            for a,b in (*w.grants["cart"].windows,w.ring.descriptor):
                guard=0 if (a,b)==w.ring.descriptor else w.ring.guard
                if (any(max(a-guard,x)<min(b+guard,y) for x,y,*_ in sources)
                        or any(max(a-guard,x)<min(b+guard,y) for s,x,y in step.exclusions if s=="cart")):
                    raise ValueError("LIST overlap with held source")
            session=None if life or w.ring.close else (w.ring.session(w),w.ring.first+len(w.requests))
            epochs.append((w.ring.first,w.ring.close))
        elif session or step.wave.ring:
            raise ValueError("changed action, route, or grant")
        else:
            epochs.append(None)
        if replace(w.model,graph=p.graph,event_prices=p.event_prices,
                   bindings=p.bindings).replay(witness=p.witness)["makespan_ticks"]!=p.result.makespan:
            raise ValueError("changed elapsed time")
        program,=(x for x in step.programs if x.name==d["program"])
        homes=tuple(sorted((h.name,h.space,h.choices,h.size) for h in step.homes))
        if (program.name,tuple(program.windows),tuple(program.pages),homes)!=state.image:
            raise ValueError("changed executable")
        by_name={x.name:x.window for x in program.pages}
        stream=iter(d["visits"])
        for n,sequence in enumerate((*program.uses,())):
            for cut,window in program.drains:
                if cut==n:
                    pages.pop(window,None)
            for key in sequence:
                visit=next(stream,None)
                slot=by_name[key]
                if (not visit or visit["id"]!=key or visit["request"]!=n or
                        (pages.get(slot)==key)==visit["load"]):
                    raise ValueError("unverified code page")
                pages[slot]=key
        if next(stream,None) is not None:
            raise ValueError("unexpected code visit")
        for c in w.carry:
            g=w.grants["cart"]
            size=c.band.sd_bytes or c.band.pi_bytes
            record=(c.address-g.guard_before,c.address+size+g.guard_after,c.band,c.lease,c.ready_event)
            if record not in sources:
                sources.append(record)
        if life:
            edge=next(edges)
            posted,refresh=js.replay(life,step,w,p,edge,posted,refresh,offset,
                                     len(epochs)==len(result.waves),sources)
            offset+=edge.before
        trace=tuple(step.precision.trace(w,p,d))
        if step.prepare is not None:
            extra,preparation=step.prepare(w,p,preparation)
            trace=extra+trace
        else:
            preparation=()
        accesses.extend(replace(a,begin=a.begin+offset,end=a.end+offset) for a in trace)
        final={(k,u):p.witness[e].end for k,u,e in step.finish}
        if len(final)!=len(step.finish):
            raise ValueError("duplicate release")
        pending=[]
        for live in active:
            users=tuple(sorted(u for u in live.users if (live.key,u) not in final))
            stop=max(final.pop((live.key,u),p.result.makespan) for u in live.users)
            for a in trace:
                if (a.op in {"PI","W","invalidate","flush"} and a.begin<stop
                        and max(a.address,live.lo)<min(a.address+a.size,live.hi)):
                    raise ValueError("unreleased output overwritten")
            for r in p.reservations:
                begin=p.witness[r.acquire].start
                if w.ring and r.space=="rdram":
                    t,=(x for x in p.transfers if x.ram==r.id)
                    begin=min(begin,p.witness[t.id+".arm"].start)
                if r.space=="rdram" and begin<stop:
                    if max(r.range[0],live.lo)<min(r.range[1],live.hi):
                        raise ValueError("pending user alias")
            if users:
                pending.append(replace(live,users=users))
        if final:
            raise ValueError("unknown handback")
        active=pending+list(step.publish)
        for i,a in enumerate(active):
            if any(a.lo<b.hi and b.lo<a.hi for b in active[i+1:]):
                raise ValueError("two outstanding writers")
        offset+=p.result.makespan
        if session and step.after:
            raise ValueError("handoff with open session")
        for f in step.after:
            if f.duration<=0 or not f.name:
                raise ValueError("invalid handoff")
            for key in f.finish:
                value,=(x for x in active if x.key==key)
                if value.users!=(f.name,):
                    raise ValueError("premature fence handback")
                active.remove(value)
            for a in f.trace:
                if (not 0<=a.begin<a.end<=f.duration or
                        a.op not in {"I","R","W","flush","invalidate","wb","SP"}):
                    raise ValueError("invalid fence operation")
                if a.op in {"W","flush","invalidate"} and any(
                        max(a.address,x.lo)<min(a.address+a.size,x.hi) for x in active):
                    raise ValueError("write before fence handback")
                accesses.append(replace(a,begin=a.begin+offset,end=a.end+offset))
            for x in f.publish:
                if (not x.users or len(set(x.users))!=len(x.users) or
                        any(x.key==y.key or max(x.lo,y.lo)<min(x.hi,y.hi) for y in active)
                        or not any(h.space=="rdram" and h.choices[0]<=x.lo<x.hi<=h.choices[0]+h.size
                                   for h in step.homes)):
                    raise ValueError("invalid handoff span")
                active.append(x)
            offset+=f.duration
        if life:
            offset+=edge.after+edge.shutdown
    if (session or state.session or
            (any(epochs) and tuple(epochs)!=selected.get("sessions"))):
        raise ValueError("missing shutdown or changed session")
    ordered=sorted(sources,key=lambda s:s[0])
    for left,right in zip(ordered,ordered[1:]):
        if left[1]>right[0]:
            raise ValueError("catalog alias")
    if (state.preparation!=preparation or state.elapsed!=offset or selected["wall"]!=offset or state.tape!=tuple(accesses)
            or state.pending!=tuple(active) or dict(state.metrics)!=selected["metrics"]
            or dict(state.pages)!=pages or tuple(sources)!=state.catalog or selected["windows"]!=state.layout):
        raise ValueError("incorrect boundary state")
    check(state.geometry,accesses,selected["metrics"],final=(dict(state.tags),dict(state.rows)))
    return True

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
