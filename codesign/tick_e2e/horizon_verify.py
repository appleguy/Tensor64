"""Replay one selected horizon without the optimizer's incremental state."""
from dataclasses import replace
from .precision_check import check
from .joint_guest import emit


def verify(stages,result,prefix=None):
    state=result.state
    rows=result.audit["rows"]
    selected=rows[result.audit["index"]]
    offset=prefix.elapsed if prefix else 0
    accesses=list(prefix.tape) if prefix else []
    active=list(prefix.pending) if prefix else []
    sources=list(prefix.catalog) if prefix else []
    pages=dict(prefix.pages) if prefix else {}
    if prefix and (prefix.layout!=state.layout or prefix.image!=state.image):
        raise ValueError("relinked across acknowledgement")
    for step,(w,p,d),early in zip(stages,result.waves,selected["issues"],strict=True):
        windows=tuple(w.grants["rdram"].windows)
        if ((early and not step.allow_early) or windows!=state.layout or windows not in [tuple(y) for _,y in step.precision.layouts]
                or w.requests!=step.wave.requests or w.carry!=step.wave.carry
                or w.grants["cart"]!=step.wave.grants["cart"]
                or w.eligible!=(step.wave.eligible if early else frozenset())
                or emit(w,p)!=d["actions"] or p.traffic.sd_calls):
            raise ValueError("changed action, route, or grant")
        if replace(w.model,graph=p.graph,event_prices=p.event_prices,
                   bindings=p.bindings).replay(witness=p.witness)["makespan_ticks"]!=p.result.makespan:
            raise ValueError("changed elapsed time")
        program,=(x for x in step.programs if x.name==d["program"])
        homes=tuple(sorted((h.name,h.space,h.choices,h.size) for h in step.homes))
        if (program.name,tuple(program.windows),tuple(program.pages),homes)!=state.image:
            raise ValueError("changed executable")
        by_name={x.name:x.window for x in program.pages}
        for visit in d["visits"]:
            key=visit["id"]
            slot=by_name[key]
            if (pages.get(slot)==key)==visit["load"]:
                raise ValueError("unverified code page")
            pages[slot]=key
        for c in w.carry:
            g=w.grants["cart"]
            size=c.band.sd_bytes or c.band.pi_bytes
            record=(c.address-g.guard_before,c.address+size+g.guard_after,c.band,c.lease,c.ready_event)
            if record not in sources:
                sources.append(record)
        trace=tuple(step.precision.trace(w,p,d))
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
                if r.space=="rdram" and p.witness[r.acquire].start<stop:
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
    ordered=sorted(sources,key=lambda s:s[0])
    for left,right in zip(ordered,ordered[1:]):
        if left[1]>right[0]:
            raise ValueError("catalog alias")
    if (state.elapsed!=offset or selected["wall"]!=offset or state.tape!=tuple(accesses)
            or state.pending!=tuple(active) or dict(state.metrics)!=selected["metrics"]
            or dict(state.pages)!=pages or tuple(sources)!=state.catalog or selected["windows"]!=state.layout):
        raise ValueError("incorrect boundary state")
    check(state.geometry,accesses,selected["metrics"],final=(dict(state.tags),dict(state.rows)))
    return True

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
