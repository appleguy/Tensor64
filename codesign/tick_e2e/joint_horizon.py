"""Compose already admitted, ordered Tick guest waves with a single link decision.

A closed cursor is a transport fence. It is neither a cache flush nor permission
to overwrite data owned by later users. A prefix is usable only after successful
handback. Do not pass hypothetical decisions or in-flight work as receipts.
"""
from collections import Counter
from dataclasses import dataclass, replace
from itertools import islice, zip_longest
from . import joint_precision as jp, joint_residency as jr
from .precision_check import check
from . import joint_session as js


@dataclass(frozen=True)
class Hold:
    key: str
    lo: int
    hi: int
    users: tuple   # external user IDs, each acknowledged once at its last event


@dataclass(frozen=True)
class Fence:
    """Closed-guest work. Access times are relative to this interval."""
    name: str
    duration: int
    trace: tuple = ()
    finish: tuple = ()   # keys with this operation as sole remaining user
    publish: tuple = ()  # output holds


@dataclass(frozen=True)
class Stage:
    wave: object
    homes: tuple
    programs: tuple
    precision: jp.Precision
    publish: tuple = ()  # Hold objects for outputs outside packet lifetimes
    finish: tuple = ()   # (value ID, user ID, final local Tick event)
    exclusions: tuple = ()
    prepaid: bool = False
    allow_early: bool = True     # False keeps matched serial placements only
    continue_after: bool = False  # next admitted group permits an open controller
    after: tuple = ()    # ordered Fence operations after guest release
    fixed_home: str = ""  # closed, transient staging in an existing data home
    prepare: object = None  # (wave, plan, incoming) -> (contacts, immutable outgoing)


@dataclass(frozen=True)
class Boundary:
    geometry: object
    layout: tuple
    image: tuple
    pages: tuple
    tags: tuple
    rows: tuple
    pending: tuple
    catalog: tuple
    elapsed: int
    metrics: tuple
    tape: tuple         # retained for independent replay only
    session: tuple = ()  # backend, absolute next ticket, optional refresh tick
    drains: tuple = ()
    preparation: tuple = ()


@dataclass(frozen=True)
class Result:
    state: Boundary
    waves: tuple        # (bound wave, verified plan, detail including emitted actions)
    audit: dict


class Conflict(ValueError):
    """A prior user or incompatible home makes one transition impossible."""


def _link(step,program):
    homes=tuple(sorted((h.name,h.space,h.choices,h.size) for h in step.homes))
    return (program.name,tuple(program.windows),tuple(program.pages),homes)


def _carry(step,w,p,prior,tape):
    # Packet RELEASE is final. Only separate outputs can remain pending.
    active={v.key:v for v in prior}
    future={k:set(v.users) for k,v in active.items()}
    end={k:p.result.makespan for k in active}
    ends={}
    for key,user,event in step.finish:
        if key not in future or user not in future[key] or event not in p.witness:
            raise ValueError("unknown final user or fence")
        future[key].remove(user)
        ends[key]=max(ends.get(key,0),p.witness[event].end)
        if not future[key]:
            end[key]=ends[key]
    # Hold through the last acknowledged user, including destination preparation.
    touched=[(a.begin,a.address,a.address+a.size) for a in tape
             if a.op in ("W","PI","invalidate","flush")]
    for t in p.transfers:
        r=next(r for r in p.reservations if r.id==t.ram)
        post=p.witness.get(t.id+(".arm" if w.ring else ".post"),p.witness[r.acquire])
        touched.append((min(post.start,p.witness[r.acquire].start),*r.range))
    for k,v in active.items():
        if any(t<end[k] and a<v.hi and v.lo<b for t,a,b in touched):
            raise Conflict("overwrite before final user")
    pending=[replace(v,users=tuple(sorted(future[k]))) for k,v in active.items() if future[k]]
    for v in step.publish:
        if (not v.users or len(set(v.users))!=len(v.users) or v.lo>=v.hi or
                v.key in active or any(h.key==v.key for h in pending) or
                not any(h.space=="rdram" and h.choices[0]<=v.lo<v.hi<=h.choices[0]+h.size
                        for h in step.homes)):
            raise ValueError("output outside linked home or ambiguous identity")
        if any(h.lo<v.hi and v.lo<h.hi for h in pending):
            raise Conflict("live output overlap")
        pending.append(v)
    return tuple(pending)


def _advance(step,program,candidate,prev,life=None,last=False):
    w,p,d,r,tape=candidate
    # Templates are memoized across issue histories. Resolve landing state
    # only on this particular branch, after relocation and before replay.
    outgoing = ()
    if step.prepare is not None:
        extra,outgoing = step.prepare(w,p,prev.preparation if prev else ())
        tape = extra+tape
    prior=prev.session if prev else ()
    opened=prior if life is None else ()
    session=()
    if w.ring:
        ident=w.ring.session(w)
        if opened and opened!=(ident,w.ring.first):
            raise Conflict("incompatible LIST continuation")
        scratch=[w.ring.descriptor]+[(a-w.ring.guard,b+w.ring.guard)
                                    for a,b in w.grants["cart"].windows]
        if any(a<hi and lo<b for a,b in scratch for space,lo,hi in step.exclusions if space=="cart"):
            raise Conflict("excluded LIST storage")
        if prev:
            if any(a<hi and lo<b for a,b in scratch for lo,hi,*_ in prev.catalog):
                raise Conflict("LIST storage overlaps retained catalog")
        if life is None and not w.ring.close:
            session=(ident,w.ring.first+len(w.requests))
    elif step.fixed_home:
        if (opened or w.carry or w.eligible or p.next_carry or p.traffic.sd_calls!=len(w.requests)):
            raise ValueError("fixed staging must be transient and closed")
        for a,b in w.grants["cart"].windows:
            if (any(a<hi and lo<b for space,lo,hi in step.exclusions if space=="cart")
                    or prev and any(a<hi and lo<b for lo,hi,*_ in prev.catalog)):
                raise Conflict("staging overlaps retained storage")
    elif opened or p.traffic.sd_calls or any(t.mode=="fill" for t in p.transfers):
        raise ValueError("horizon requires acknowledged catalog sources")
    if any(a.end>r["wall"] for a in tape):
        raise ValueError("trace escapes guest handback")
    # The same immutable catalog may be referenced again, never rebound in place.
    catalog=list(prev.catalog if prev else ())
    for c in w.carry:
        if c.space!="cart" or not c.lease or not c.ready_event:
            raise ValueError("missing catalog acknowledgement")
        span=(*w.grants["cart"].bounds(c.address,jr._band_size("cart",c.band)),c.band,c.lease,c.ready_event)
        if span not in catalog:
            if any(lo<span[1] and span[0]<hi for lo,hi,*_ in catalog):
                raise Conflict("unacknowledged cart replacement")
            catalog.append(span)
    if {(r.band,r.address) for r in p.next_carry}!={(r.band,r.address) for r in w.carry}:
        raise ValueError("horizon requires unchanged catalog through handback")
    pending=_carry(step,w,p,prev.pending if prev else (),tape)
    elapsed=r["wall"]
    if session and step.after:
        raise Conflict("cannot insert closed-guest work inside a session")
    for f in step.after:
        if (f.duration<=0 or not f.name or any(a.end>f.duration or a.begin<0 for a in f.trace)
                or any(a.op not in ("R","W","I","wb","flush","invalidate","SP") for a in f.trace)):
            raise ValueError("invalid fence interval")
        live={x.key:x for x in pending}
        for key in f.finish:
            if key not in live or live.pop(key).users!=(f.name,):
                raise ValueError("missing final fence user")
        for a in f.trace:
            if a.op in ("W","flush","invalidate") and any(
                    a.address<x.hi and x.lo<a.address+a.size for x in live.values()):
                raise Conflict("fence clobbers live output")
        for x in f.publish:
            if (x.key in live or not x.users or len(set(x.users))!=len(x.users) or
                    not any(h.space=="rdram" and h.choices[0]<=x.lo<x.hi<=h.choices[0]+h.size
                            for h in step.homes)):
                raise ValueError("invalid fence output")
            if any(x.lo<y.hi and y.lo<x.hi for y in live.values()):
                raise Conflict("overlapping fence outputs")
            live[x.key]=x
        pending=tuple(live.values())
        tape+=tuple(replace(a,begin=a.begin+elapsed,end=a.end+elapsed) for a in f.trace)
        elapsed+=f.duration
    tags=dict(prev.tags) if prev else {}
    rows=dict(prev.rows) if prev else {}
    cost=Counter(dict(prev.metrics)) if prev else Counter()
    cost.pop("dirty_end",None)   # terminal inventory, never billed at internal cuts
    cost.update(jp.metrics(step.precision.geometry,tape,cache=tags,rows=rows))
    pages=dict(prev.pages) if prev else {}
    by_id={x.name:x.window for x in program.pages}
    drains=iter(sorted(program.drains))
    drain=next(drains,None)
    for visit in d["visits"]:
        while drain and drain[0]<=visit["request"]:
            pages.pop(drain[1],None)
            drain=next(drains,None)
        k=visit["id"]
        window=by_id[k]
        if visit["load"]!=(pages.get(window)!=k):
            raise ValueError("inconsistent IMEM carry")
        pages[window]=k
    while drain:
        pages.pop(drain[1],None)
        drain=next(drains,None)
    offset=prev.elapsed if prev else 0
    drains=prev.drains if prev else ()
    if life is not None:
        try:
            edge,session=js.advance(life,step,w,p,prior,offset,elapsed,last,catalog)
        except ValueError as error:
            raise Conflict(str(error)) from error
        drains+=(edge,)
        offset+=edge.before
        elapsed+=edge.after+edge.shutdown
    shifted=tuple(replace(a,begin=a.begin+offset,end=a.end+offset) for a in tape)
    return Boundary(step.precision.geometry,tuple(r["windows"]),_link(step,program),
                    tuple(pages.items()),tuple(tags.items()),tuple(rows.items()),pending,
                    tuple(catalog),offset+elapsed,tuple(cost.items()),
                    (prev.tape if prev else ())+shifted,session,drains,outgoing)


def _price_contacts(rows, incumbent, bind):
    """Only the adapter knows which matched contacts are still exposed.

    Price a complete offered set relative to its checked incumbent. Never mix
    priced alternatives with an assumed zero for a missing member.
    """
    if not callable(bind):
        raise ValueError("expected a bound contact price provider")
    # The callback can supply only the residual, never replace a row or its costs.
    result = bind(tuple(dict(r,metrics=dict(r["metrics"])) for r in rows), incumbent)
    if not isinstance(result,dict):
        return dict(priced=False, reason="no matched contact prices")
    if result.get("exposed_contact_ticks") is None:
        return dict(priced=False, reason=result.get("reason", "no matched contact prices"))
    basis, ticks = result.get("basis"), result["exposed_contact_ticks"]
    if (not isinstance(basis,str) or not basis.strip() or not isinstance(ticks,(tuple,list))
            or len(ticks)!=len(rows) or any(type(x) is not int for x in ticks)
            or ticks[incumbent]!=0 or any(r["wall"]+r.get("exposed_issue_ticks",0)+x<0
                                         for r,x in zip(rows,ticks))):
        return dict(priced=False, reason="incomplete or mismatched contact prices")
    for r,x in zip(rows,ticks,strict=True):
        r["exposed_contact_ticks"] = x
    return dict(priced=True, basis=basis)


def select_rows(rows, prices, seconds, *, truncated=False, timing=None):
    """Bind a known layout and issue sequence to the current checked candidates."""
    options={}
    if timing is not None:
        layout=tuple(map(tuple,timing["windows"]))
        issues=tuple(timing["issues"])
        matches=[i for i,r in enumerate(rows) if tuple(map(tuple,r["windows"]))==layout
                 and tuple(r["issues"])==issues]
        if len(matches)!=1:
            raise ValueError("expected one legal timing incumbent")
        options=dict(incumbent=matches[0],margin_ticks=timing["margin_ticks"])
    for row in rows:
        row.pop("exposed_contact_ticks",None)
    contact = None
    if timing is not None and timing.get("contact_prices") is not None:
        contact = _price_contacts(rows,options["incumbent"],timing["contact_prices"])
        for row in rows:
            row.pop("contact_trace",None)
    if 0 < sum("exposed_issue_ticks" in r for r in rows) < len(rows):
        raise ValueError("incomplete exposed issue costs")
    costed=any("exposed_issue_ticks" in r or "exposed_contact_ticks" in r for r in rows)
    ranked=[dict(r,wall=r["wall"]+r.get("exposed_issue_ticks",0)+r.get("exposed_contact_ticks",0))
            for r in rows] if costed else rows
    index,status=jp.choose(ranked,prices,seconds,**options)
    if costed:
        for row, ranking in zip(rows,ranked,strict=True):
            row["delta"]=ranking["delta"]
    audit=dict(rows=rows,index=index,status=status,truncated=truncated,prices=prices)
    if options:
        audit["timing"]=options
    if contact is not None:
        audit["contact_prices"]=contact
    return audit


def _dense_table(steps,orders,limit):
    """One program and one closed catalog transition per issue bit."""
    layouts=steps[0].precision.layouts
    if (len(layouts)<2 or not orders or len(layouts)*len(orders)>limit or
            len({label for label,_ in layouts})!=len(layouts) or
            len({tuple(x) for _,x in layouts})!=len(layouts)):
        return False
    for s in steps:
        w=s.wave
        if (s.precision.layouts!=layouts or len(s.programs)!=1 or s.fixed_home or
                w.policy.mode!="fixed" or w.policy.fixed_addresses or
                w.ring or w.assembly or w.pages is not None or w.cache is not None or
                any(c.space!="cart" for c in w.carry) or w.grants["rdram"].exclusions):
            return False
    return True


def _relocate(step,windows,label,variants):
    """Move transient leases by slot. All homes and cart addresses stay fixed.

    bind checks full envelopes, sizes, alignment, guards and exclusions. With
    disjoint payload-only slots of unchanged lengths, both the guest CP domain
    (slot indices) and every lease intersection are identical. The replay
    graph, actions, and page visits therefore remain valid. No cache, DRAM or
    hold decision is transported between layouts.
    """
    blocked=tuple(step.exclusions)+tuple(
        (h.space,h.choices[0],h.choices[0]+h.size) for h in step.homes)
    ram=jp.bind(step.wave,step.precision,windows,blocked).grants["rdram"]
    for w,p,d,r,_ in variants:
        bases={a:c for (a,b),(c,e) in zip(w.grants["rdram"].windows,windows,strict=True)}
        choice=replace(w,grants={**w.grants,"rdram":ram})
        placed=[]
        for x in p.reservations:
            if x.space=="rdram":
                addr=bases[x.address]
                x=replace(x,address=addr,range=ram.bounds(addr,x.size))
            placed.append(x)
        placed=tuple(placed)
        result=replace(p.result,placement={b.name:b.fixed_address for b in jr._buffers(placed)})
        plan=replace(p,reservations=placed,result=result,
                     bindings=jr._bindings(p.transfers,placed,p.groups))
        trace=tuple(step.precision.trace(choice,plan,d))
        # Standalone (empty-cache) costs are not a horizon input. _advance
        # prices the actual incoming state, then check replays the whole row.
        row=dict(label=label,windows=windows,early=r["early"],wall=r["wall"])
        yield choice,plan,d,row,trace


def select_horizon(stages,*,prefix=None,limit=128,orders=(),continuous=False,lifetimes=(None,),
                   timing=None, issue_costs=(), share_dense=False):
    """Select one joint table row using the existing precision CP-SAT objective.

    Input is the known sequence only. All stages share one complete link and
    hardware model. A timeout returns the declared incumbent or, for an
    exploratory search, the first feasible full path.
    """
    steps=tuple(stages)
    lifetimes=tuple(lifetimes)
    if (not lifetimes or any(l is not None and not isinstance(l,js.Lifetime) for l in lifetimes)
            or any(l and l.open_at>=len(steps) for l in lifetimes)
            or (prefix and prefix.session)):
        raise ValueError("invalid controller option or unacknowledged prefix")
    if not steps or limit<1:
        raise ValueError("missing horizon or invalid limit")
    spec=steps[0].precision
    if prefix and prefix.geometry!=spec.geometry:
        raise ValueError("invalid initial geometry")
    for s in steps:
        w=s.wave
        if (s.precision.geometry!=spec.geometry or s.precision.prices!=spec.prices or
                w.policy.mode!="fixed" or not w.requests or
                (s.fixed_home and (w.ring or w.eligible or w.carry or s.allow_early or
                    w.policy.keep or s.continue_after or len(w.grants["rdram"].windows)!=1)) or
                (not w.ring and not s.fixed_home and {r.band.id for r in w.requests}!={c.band.id for c in w.carry}) or
                (w.ring and (w.ring.managed or w.ring.first or not w.ring.close or w.carry)) or
                any(r.known_after not in w.known for r in w.requests)):
            raise ValueError("inconsistent hardware or unadmitted request")
    # Restrict enumeration to issue profiles the caller can lower. The
    # actual issue edges are still selected and checked by guest.plan.
    if any(len(o)!=len(steps) or any(type(b)!=bool for b in o) for o in orders):
        raise ValueError("invalid issue profile")
    if issue_costs and (len(issue_costs)!=len(steps) or any(
            len(cost)!=2 or any(type(t) is not int or t<0 for t in cost) for cost in issue_costs)):
        raise ValueError("invalid exposed implementation costs")
    dense=(share_dense and prefix is None and lifetimes==(None,)
           and _dense_table(steps,orders,limit))
    templates={}
    timeouts={}
    memo={}
    def paths(i,prev,parts,option,root=None):
        life=lifetimes[option]
        if life and i<life.open_at:
            life=None
        if i==len(steps):
            yield prev,parts,option
            return
        step=steps[i]
        seen=[]
        for label,windows in step.precision.layouts:
            if prev and tuple(windows)!=prev.layout:
                continue
            for n,program in enumerate(step.programs):
                if root is not None and (label,n)!=root:
                    continue
                if prev and _link(step,program)!=prev.image:
                    continue
                pages=prev.pages if prev else ()
                modes=[step.wave.ring]
                if step.wave.ring:
                    first=prev.session[1] if prev and prev.session else 0
                    modes=[replace(step.wave.ring,first=first)]
                    if life is not None:
                        modes=[replace(modes[0],close=False,managed=True)]
                    elif (not lifetimes[option] or i+1!=lifetimes[option].open_at) and step.continue_after and i+1<len(steps) and steps[i+1].wave.ring:
                        modes.append(replace(modes[0],close=False))
                        if continuous:
                            modes=modes[-1:]
                for ring in modes:
                    key=(i,tuple(windows),n,pages,ring)
                    invariant=(i,n,pages)
                    template=timeouts.get(key,templates.get(invariant))
                    if key not in memo and template is not None:
                        memo[key]=list(_relocate(step,windows,label,template))
                    if key not in memo:
                        single=replace(step.precision,layouts=((label,windows),))
                        homes,blocked=step.homes,step.exclusions
                        if step.fixed_home:
                            # This home participates in the static link, but is not an
                            # alternative packed destination. Charge its exact sublease.
                            parent,=(h for h in homes if h.name==step.fixed_home and
                                     h.space=="rdram" and h.kind=="data" and len(h.choices)==1)
                            local=tuple(step.wave.grants["rdram"].windows)
                            lo=parent.choices[0]
                            if any(lo<b and a<lo+parent.size for a,b in windows):
                                raise Conflict("linked staging alias")
                            single=replace(single,envelopes=((lo,lo+parent.size),),
                                           layouts=((label,local),),guards=((0,0),))
                            homes=tuple(h for h in homes if h!=parent)
                            blocked=tuple(blocked)+tuple(("rdram",a,b) for a,b in windows)
                        variants=jp.variants(replace(step.wave,ring=ring),homes,(program,),single,limit=1,
                                exclusions=blocked,prepaid=step.prepaid,resident_pages=pages,
                                serial_primary=bool(issue_costs))
                        memo[key]=[(w,p,d,dict(row,windows=windows),trace)
                                   for w,p,d,row,trace in variants]
                        if dense:
                            # A landing timeout takes the deterministic guest
                            # fallback. Reuse it only to reconstruct that row,
                            # never for another layout's first attempt.
                            if any(p.candidates_unknown for _,p,_,_,_ in variants):
                                timeouts[key]=variants
                            else:
                                templates[invariant]=variants
                    for c in (reversed(memo[key]) if ring else memo[key]):
                        if not step.allow_early and c[3]["early"]:
                            continue
                        if orders:
                            issues=tuple(x[3]["early"] for x in parts)+(c[3]["early"],)
                            if not any(tuple(o[:i+1])==issues for o in orders):
                                continue
                        try:
                            new=_advance(step,program,c,prev,life,i==len(steps)-1)
                        except Conflict:
                            continue
                        # Permission is not an event. E.g. one destination or no
                        # eligible edge produces the identical checked transition.
                        transition=(new,c[2]["actions"],c[3]["early"] if orders else None)
                        if transition in seen:
                            continue
                        seen.append(transition)
                        yield from paths(i+1,new,parts+(c,),option)

    def bounded():
        roots=[(label,n) for label,windows in spec.layouts
               for n in range(len(steps[0].programs))]
        if len(lifetimes)==1 and len(roots)*2**sum(s.allow_early for s in steps)<=limit:
            yield from paths(0,prefix,(),0)
            return
        # An issue-rich first layout must not consume the entire budget.
        live=[paths(0,prefix,(),n,key) for key in roots for n in range(len(lifetimes))]
        while live:
            again=[]
            for branch in live:
                path=next(branch,None)
                if path is not None:
                    yield path
                    again.append(branch)
            live=again

    # The usual round robin suspends a generator holding all prefixes
    # per root. For a complete dense table, score one root at a time and
    # restore traversal order before tie breaking. Retain only row data.
    candidates=[]
    def enumerate_rows():
        if not dense:
            candidates.extend(islice(bounded(),limit+1))
            yield from candidates[:limit]
            return
        for label,_ in spec.layouts:
            memo.clear()
            for rank,path in enumerate(paths(0,None,(),0,(label,0))):
                candidates.append((label,rank))
                yield path

    compare = timing and timing.get("compare_actions")
    if compare:
        target = tuple(map(tuple,timing["windows"])), tuple(timing["issues"])
    rows=[]
    for state,parts,option in enumerate_rows():
        check(spec.geometry,state.tape,dict(state.metrics),
              final=(dict(state.tags),dict(state.rows)))
        issues=tuple(r["early"] for _,_,_,r,_ in parts)
        if compare and (state.layout,issues)==target:
            # Retain only the incumbent actions during the existing traversal.
            incumbent_actions = [detail["actions"] for _,_,detail,_,_ in parts]
        rows.append(dict(label=parts[0][3]["label"],windows=state.layout,
                         program=state.image[0],early=any(issues),issues=issues,
                         wall=state.elapsed,metrics=dict(state.metrics)))
        if timing is not None and timing.get("contact_prices") is not None:
            rows[-1]["contact_trace"] = tuple(
                (tuple(request.band for request in w.requests),tuple(map(tuple,d["actions"])))
                for w,_,d,_,_ in parts)
        if issue_costs:
            # Charge the consequence of actual early launches. Early permission
            # alone is insufficient when the selected program emitted no early PI.
            launches = []
            for _,_,detail,_,_ in parts:
                issued = []
                used = 0
                for req,op,_,_ in detail["actions"]:
                    if op == "PI_ISSUE" and req > used:
                        issued.append(req)
                    used += op == "USE"
                launches.append(tuple(issued))
            rows[-1]["early_launches"] = tuple(launches)
            rows[-1]["exposed_issue_ticks"] = sum(
                pair[bool(indices)] for pair,indices in zip(issue_costs,launches,strict=True))
        if lifetimes!=(None,):
            rows[-1]["lifetime"]=option
        if any(w.ring for w,*_ in parts):
            rows[-1]["sessions"]=tuple((w.ring.first,w.ring.close) if w.ring else None
                                       for w,*_ in parts)
    if not candidates:
        raise Conflict("no complete checked continuation")
    if dense and len(spec.layouts)*2**sum(s.allow_early for s in steps)>limit:
        # Stable by root within each round, including roots with conflicts.
        order=sorted(range(len(rows)),key=lambda j:candidates[j][1])
        candidates=[candidates[j] for j in order]
        rows=[rows[j] for j in order]
    audit=select_rows(rows,spec.prices,spec.seconds,truncated=len(candidates)>limit,timing=timing)
    if dense:
        label,rank=candidates[audit["index"]]
        memo.clear()
        state,parts,_=next(islice(paths(0,None,(),0,(label,0)),rank,None))
    else:
        state,parts,_=candidates[audit["index"]]
    waves=tuple((w,p,d) for w,p,d,_,_ in parts)
    result=Result(state,waves,audit)
    from .horizon_verify import verify
    verify(steps,result,prefix,lifetimes=lifetimes)
    if compare:
        changes = []
        for index,(old,(_,_,detail)) in enumerate(zip(incumbent_actions,waves,strict=True)):
            changed = [(i,a,b) for i,(a,b) in enumerate(zip_longest(old,detail["actions"]))
                       if a!=b]
            if changed:
                changes.append(dict(step=index,changed_positions=len(changed),first=changed[0]))
        audit["action_changes"] = changes
    return result

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
