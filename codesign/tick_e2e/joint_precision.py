"""Finite linked address / issue alternatives on joint_homes and Tick witnesses."""
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from ortools.sat.python import cp_model
from . import joint_guest as guest


@dataclass(frozen=True)
class Geometry:
    base: int
    banks: int
    bank_bytes: int
    row: int
    i_line: int
    i_sets: int
    d_line: int
    d_sets: int

    def __post_init__(self):
        if (min(self.banks,self.bank_bytes,self.row,self.i_line,self.i_sets,
                self.d_line,self.d_sets)<=0 or self.bank_bytes%self.row):
            raise ValueError("invalid contiguous bank mapping")


@dataclass(frozen=True)
class Access:
    begin: int
    end: int
    op: str  # I, R, W, invalidate, flush, index (whole D), PI or SP
    address: int
    size: int


@dataclass(frozen=True)
class Precision:
    geometry: Geometry
    # Named complete tuples. Bind only slices of caller-supplied physical envelopes.
    envelopes: tuple
    layouts: tuple
    trace: object
    prices: dict
    seconds: float
    # Padding around a live landing, outside its payload.
    guards: tuple
    # An already-executed prefix in model tests. An empty tuple starts
    # unseeded. These contacts do not enter the candidate's elapsed cost.
    # Share a prefix only when its addresses are placement-independent.
    # A callback receives the materialized candidate (wave, plan, detail)
    # and binds any earlier accesses to its actual allocations.
    entry_contacts: tuple[Access, ...] | Callable[..., Iterable[Access]] = ()

    def with_hot(self, contacts):
        """Add disjoint CPU contacts per candidate. Base contacts win time ties."""
        from .hot_memory import resolved

        def combined(wave, plan, detail):
            yield from self.trace(wave, plan, detail)
            yield from resolved(contacts(wave, plan, detail), plan.result.makespan)

        return replace(self, trace=combined)


def candidate_metrics(spec, accesses, wave=None, plan=None, detail=None):
    """Seed each candidate from its independently checked prefix."""
    from .precision_check import check

    cache, rows = {}, {}
    prefix = spec.entry_contacts
    if callable(prefix):
        if wave is None or plan is None or detail is None:
            raise ValueError("entry contact binding requires a materialized candidate")
        prefix = tuple(prefix(wave, plan, detail))
    if prefix:
        prefix_cost = metrics(spec.geometry, prefix, cache=cache, rows=rows)
        check(spec.geometry, prefix, prefix_cost, final=(cache, rows))
    initial = cache.copy(), rows.copy()
    costs = metrics(spec.geometry, accesses, cache=cache, rows=rows)
    check(spec.geometry, accesses, costs, initial=initial, final=(cache, rows))
    return costs


def split(g,a):
    """Rows in ascending byte order. Affine streaming time is a sensitivity."""
    lo = a.address-g.base
    pos = lo
    while pos<lo+a.size:
        stop = min(lo+a.size,(pos//g.row+1)*g.row)
        bank,off = divmod(pos,g.bank_bytes)
        left = a.begin+(a.end-a.begin)*(pos-lo)//a.size
        right = a.begin+(a.end-a.begin)*(stop-lo)//a.size
        # A sub-tick tail still touches a row, but receives no overlap time.
        yield (left,right,a.op,bank,off//g.row)
        pos=stop


def metrics(g,access,*,cache=None,rows=None):
    # Direct-mapped, read/write allocate. Hit operations inspect physical tags.
    # D_*_lines counts issued CACHE instructions, including tag misses.
    # Prices may rank this work independently of writebacks and elapsed time.
    cache = {} if cache is None else cache
    traffic = []
    counts = Counter()
    def evict(key,a,remove):
        old,dirty = cache[key]
        if dirty:
            counts["writeback"]+=1
            traffic.append(Access(a.begin,a.end,"CPU",old*g.d_line,g.d_line))
            cache[key]=(old,False)
        if remove:
            del cache[key]
    for a in sorted(access,key=lambda a:a.begin):
        if not (g.base<=a.address<a.address+a.size<=g.base+g.bank_bytes*g.banks
                and 0<=a.begin<a.end):
            raise ValueError("access outside domain")
        if a.op in ("PI","SP"):
            traffic.append(a)
            continue
        if a.op=="index":
            counts["D_index_lines"] += g.d_sets
            for key in list(cache):
                if key[0]=="D":
                    evict(key,a,True)
            continue
        if a.op not in ("I","R","W","flush","invalidate","wb"):
            raise ValueError("unknown access")
        kind,width,sets = ("I",g.i_line,g.i_sets) if a.op=="I" else ("D",g.d_line,g.d_sets)
        tags = range(a.address//width,(a.address+a.size-1)//width+1)
        if a.op in ("flush","invalidate","wb"):
            counts["D_"+a.op+"_lines"] += len(tags)
            # Maintenance never allocates. For long spans only resident hits
            # can change state. Preserve ascending physical eviction order.
            if len(tags)>sets:
                lo,hi=tags.start,tags.stop
                tags=sorted(t for (k,_),(t,_) in cache.items() if k==kind and lo<=t<hi)
        for tag in tags:
            key = kind,tag%sets
            prev,dirty = cache.get(key,(None,False))
            if a.op in ("flush","invalidate","wb"):
                if prev==tag:
                    if a.op=="invalidate" and dirty:
                        raise ValueError("discarding dirty data")
                    evict(key,a,a.op!="wb")
                continue
            if prev!=tag:
                if prev is not None:
                    counts[kind+"_replace"]+=1
                    evict(key,a,True)
                counts[kind+"_miss"]+=1
                traffic.append(Access(a.begin,a.end,"CPU",tag*width,width))
                dirty=False
            else:
                counts[kind+"_hit"]+=1
            cache[key]=tag,dirty or a.op=="W"
    counts["dirty_end"]=sum(d for _,d in cache.values())
    active=[]
    last={} if rows is None else rows
    # Many lines of a CPU access can share the very same timed row.
    # Adjacent identical segments cannot change the open page twice, and
    # they overlap only other actors. Count every cross-product pair.
    segments=Counter(seg for a in traffic for seg in split(g,a))
    for start,end,who,bank,row in sorted(segments):
        copies=segments[start,end,who,bank,row]
        counts[who+"_rows"]+=copies
        if bank in last and last[bank]!=row:
            counts["row_change"]+=1
        last[bank]=row
        if start==end:
            continue
        active=[s for s in active if s[1]>start]
        for _,finish,peer,other,page,multiplicity in active:
            if peer==who:
                continue
            pair="_".join(sorted((who,peer)))
            overlap=(min(finish,end)-start)*copies*multiplicity
            counts[pair+"_overlap"]+=overlap
            if bank==other:
                counts[pair+("_same" if page==row else "_conflict")]+=overlap
        active.append((start,end,who,bank,row,copies))
    return dict(counts)


def bind(wave, spec, windows, exclusions):
    if not len(windows)==len(spec.envelopes)==len(wave.grants["rdram"].windows)==len(spec.guards):
        raise ValueError("missing grant or guards")
    guarded=[]
    g=spec.geometry
    old=wave.grants["rdram"]
    for (a,b),(lo,hi),(l,r),(x,y) in zip(windows,spec.envelopes,spec.guards,old.windows):
        if (not g.base<=lo<=a-l<=a<b<=b+r<=hi<=g.base+g.banks*g.bank_bytes
                or a%old.align or b-a!=y-x
                or any(s=="rdram" and a-l<end and start<b+r for s,start,end in exclusions)
                or any(a-l<end and start<b+r for start,end in old.exclusions)):
            raise ValueError("unadmitted landing")
        guarded.append((a-l,b+r))
    if any(b>c for (_,b),(c,_) in zip(sorted(guarded),sorted(guarded)[1:])):
        raise ValueError("overlapping guarded landings")
    return replace(wave,grants={**wave.grants,"rdram":replace(old,windows=tuple(windows))})


def variants(wave, homes, programs, spec, *, limit, exclusions, serial_primary=False, **options):
    """Exact table over verified Tick schedules. No extrapolation outside alternatives."""
    from .joint_homes import select
    if not spec.layouts or limit<=0 or spec.seconds<0:
        raise ValueError("missing layout or budget")
    if not programs or any(len(home.choices)!=1 for home in homes):
        raise ValueError("precision requires complete linked images")
    if len(programs)>1 and options.get("prepaid"):
        raise ValueError("aggregate page costs require a single measured image")
    # The hardware homes are static reservations; even unused tail bytes
    # must not alias the linked program. Tick checks shorter live subleases.
    blocked=tuple(exclusions)+tuple((home.space,home.choices[0],home.choices[0]+home.size)
                                    for home in homes)
    candidates=[]
    from itertools import product, islice
    combinations=product(spec.layouts,programs)
    for (label,windows),program in islice(combinations,limit):
        w=bind(wave,spec,windows,blocked)
        for early in (True,False):
            # "early" indicates permission. Inspect actions for actual launches.
            choice=w if early else replace(w,eligible=frozenset())
            if (not early and w.policy.mode=="fixed" and not w.assembly
                    and all(t.mode!="fill" for t in fast.transfers)):
                # The schedule is different, the linked program is identical.
                # Reuse the compute and halted-load prices that select charged,
                # without importing events specific to the overlapped schedule.
                prices={k:fast.event_prices[k] for k in w.model.event_prices}
                charged=replace(w,model=replace(w.model,event_prices=prices))
                choice=replace(charged,eligible=frozenset())
                plan=guest.matched_serial(charged,fast,primary_only=serial_primary)
                detail=dict(fast_detail,actions=guest.emit(choice,plan),
                            score=(plan.result.makespan,*fast_detail["score"][1:]),
                            uses=[dict(request=i,first=vars(plan.witness[t.consumers[0]]),
                                  release=vars(plan.witness[t.events["ram_release"]]))
                                  for i,t in enumerate(plan.transfers)])
                replay=replace(choice.model,graph=plan.graph,event_prices=plan.event_prices,
                               bindings=plan.bindings).replay(witness=plan.witness)
                if replay["makespan_ticks"]!=plan.result.makespan:
                    raise ValueError("unverified serial alternative")
            else:
                detail,plan=select(choice,homes,(program,),exclusions=exclusions,limit=limit,**options)
            if early:
                fast,fast_detail=plan,detail
            if detail["bounded"]:
                raise ValueError("incomplete inner alternatives")
            # Only an adapter may supply the actual access trace for a candidate.
            accesses=tuple(spec.trace(choice,plan,detail))
            costs=candidate_metrics(spec,accesses,choice,plan,detail)
            variant={"program":program.name} if len(programs)>1 else {}
            candidates.append((choice,plan,detail,dict(variant,label=label,windows=windows,early=early,
                              wall=plan.result.makespan,metrics=costs),accesses))
    return candidates


def optimize(wave, homes, programs, spec, *, limit, exclusions, **options):
    candidates=variants(wave,homes,programs,spec,limit=limit,exclusions=exclusions,**options)
    rows=[r for _,_,_,r,_ in candidates]
    index,status=choose(rows,spec.prices,spec.seconds)
    w,p,d,_,_=candidates[index]
    if guest.emit(w,p)!=d["actions"]:
        raise ValueError("action mismatch")
    return dict(d,precision=dict(index=index,status=status,prices=spec.prices,
                truncated=len(spec.layouts)*len(programs)>limit,rows=rows)),p


def choose(rows,prices,seconds,*,incumbent=None,margin_ticks=0):
    """Choose a feasible joint row. A known deployment gets a time-only margin.

    Without an incumbent this is the original exploratory sensitivity search.
    With one, keep it unless a complete path saves strictly more than the
    declared ticks. Sensitivity ranks only break ties between faster paths.
    """
    if not rows or any(type(v)!=int for v in prices.values()) or prices.get("wall",0)<=0:
        raise ValueError("provide explicit positive wall scale")
    model=cp_model.CpModel()
    initial=0 if incumbent is None else incumbent
    if (type(initial) is not int or not 0<=initial<len(rows) or
            type(margin_ticks) is not int or margin_ticks<0 or
            (incumbent is None and margin_ticks)):
        raise ValueError("invalid timing comparator")
    pick=model.new_int_var(0,len(rows)-1,"choice")
    model.add_hint(pick,initial)
    # One table row admits a complete joint assignment, never a combination
    # of independently minimal cache, DRAM, and timing columns.
    starts=[tuple(a for a,b in r["windows"]) for r in rows]
    early=model.new_bool_var("issue_ahead")
    columns=[pick,early]
    table=[[i,int(r["early"]),*starts[i]] for i,r in enumerate(rows)]
    for i,values in enumerate(zip(*starts,strict=True)):
        columns.append(model.new_int_var(min(values),max(values),f"base_{i}"))
    issues=[]
    for i,values in enumerate(zip(*(r.get("issues",()) for r in rows),strict=True)):
        var=model.new_bool_var(f"wave_issue_{i}")
        columns.append(var)
        issues.append(var)
        for row,val in zip(table,values):
            row.append(int(val))
    objective=[]
    for key,cost in prices.items():
        values=[r["wall"] if key=="wall" else r["metrics"].get(key,0) for r in rows]
        col=model.new_int_var(min(values),max(values),key)
        if key=="wall":
            wall=col
        for row,val in zip(table,values):
            row.append(val)
        columns.append(col)
        objective.append((col-values[0])*cost)
    def total(row):
        return sum(v*(row["wall"] if k=="wall" else row["metrics"].get(k,0))
                   for k,v in prices.items())
    if incumbent is None:
        model.add(sum(objective)<=0)
        model.minimize(len(rows)*sum(objective)+pick)
        expected=min(range(len(rows)),key=lambda i:total(rows[i]))
    else:
        # Filter whole joint assignments, never splice a schedule onto
        # another address. The hint and the timeout fallback stay admissible.
        limit=rows[initial]["wall"]-margin_ticks
        table=[r for r in table if r[0]==initial or rows[r[0]]["wall"]<limit]
        tie=model.new_int_var(0,len(rows)-1,"sensitivity_rank")
        columns.append(tie)
        for rank,r in enumerate(sorted(table,key=lambda r:total(rows[r[0]]))):
            r.append(rank)
        model.minimize(len(rows)*wall+tie)
        expected=min((r[0] for r in table),key=lambda i:(rows[i]["wall"],total(rows[i])))
    model.add_allowed_assignments(columns,table)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=seconds
    rc=solver.solve(model)
    if rc not in (cp_model.OPTIMAL,cp_model.FEASIBLE,cp_model.UNKNOWN):
        raise ValueError(solver.status_name(rc))
    best=initial if rc==cp_model.UNKNOWN else solver.value(pick)
    for row in rows:
        row["delta"]=total(row)-total(rows[0])
    if rc!=cp_model.UNKNOWN and (
            solver.value(early)!=rows[best]["early"] or
            tuple(solver.value(x) for x in issues)!=tuple(rows[best].get("issues",())) or
            tuple(solver.value(x) for x in columns[2:2+len(starts[best])])!=starts[best]):
        raise ValueError("mismatched joint assignment")
    if rc==cp_model.OPTIMAL and best!=expected:
        raise ValueError("enumeration disagrees with solver")
    return best,solver.status_name(rc)

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
