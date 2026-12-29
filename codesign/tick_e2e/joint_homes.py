"""Select admitted homes and halted program loads on a shared Tick guest wave."""
from dataclasses import dataclass, replace, asdict
from itertools import product, islice
from math import ceil
from codesign.tick_e2e import imem_paging as ip, joint_guest as guest, placement
from codesign.tick_e2e.inventory import Quantity
from scripts.audit_icache_hotset import lines_of


@dataclass(frozen=True)
class Home:
    name: str
    existing: int
    size: int
    choices: tuple
    align: int = 1
    space: str = "rdram"
    kind: str = "data"
    birth: str = ""
    release: str = ""


@dataclass(frozen=True)
class View:
    """An active byte interval carried by one parent allocation."""
    name: str
    parent: str
    offset: int
    size: int


@dataclass(frozen=True)
class Page:
    name: str
    backing: str
    size: int
    window: str
    pc: int
    rule: str = "mismatch"


@dataclass(frozen=True)
class Program:
    name: str
    windows: tuple
    pages: tuple
    # One tuple per ordered request. Each element is a safe-point page ID.
    uses: tuple
    compute: tuple = ()
    drains: tuple = ()  # (request ordinal before which to invalidate, window)
    payloads: tuple = ()  # immutable invocation data parallel to uses, even on hits


def catalog(program):
    windows = ip.validate_layout(program.windows)
    rows = []
    seen = set()
    for p in program.pages:
        win = windows[p.window]
        addr = win.start_bytes
        if (p.name in seen or not p.backing or win.executing or addr%8 or p.size%8 or
                not 0<p.size<=win.size_bytes or p.pc%4 or not addr<=p.pc<addr+p.size or
                p.rule not in ("mismatch","head_begin")):
            raise ValueError("invalid linked page "+p.name)
        seen.add(p.name)
        rows.append(dict(ordinal=len(rows),id=p.name,backing=p.backing,pc=p.pc,
                         address=addr,size=p.size,load=True,rule=p.rule,action="halt_load_join"))
    return rows


def page_actions(program, resident_pages=()):
    """No live PC, queued DMA or external owner may cross these load points."""
    if any(w.start_bytes%8 for w in program.windows):
        raise ValueError("misaligned IMEM window")
    catalog(program)
    pages = {p.name:p for p in program.pages}
    resident, costs, rows = dict(resident_pages), {}, []
    if any(not 0<=i<=len(program.uses) or w not in {x.name for x in program.windows}
           for i,w in program.drains):
        raise ValueError("invalid program drain")
    if program.payloads and len(program.payloads) != len(program.uses):
        raise ValueError("missing request payloads")
    for i,sequence in enumerate(program.uses):
        for ordinal,window in program.drains:
            if ordinal==i:
                resident.pop(window,None)
        payloads = program.payloads[i] if program.payloads else (None,) * len(sequence)
        for name, payload in zip(sequence, payloads, strict=True):
            p = pages[name]
            load = resident.get(p.window)!=name
            if load and name not in costs:
                req = ip.PageLoad(name,p.window,mode="halted")
                cost = ip.predict_exposed_stall({name:p.size},program.windows,[req])
                costs[name] = ceil(cost.exposed_ticks)
            resident[p.window] = name
            row = dict(request=i,id=name,load=load,ticks=costs[name] if load else 0)
            if payload is not None:
                key, spans, inputs = payload
                if key != name:
                    raise ValueError("payload belongs to another page")
                row["dmem"] = dict(spans)
                if inputs:
                    row["payload_dma"] = inputs
            rows.append(row)
    return rows


def conflicts(homes, addresses, pairs, line_bytes, sets, views=()):
    """Static indexed footprint intersections. No activity counts inferred."""
    by_id = {h.name:h for h in homes}
    addresses = dict(addresses)
    for v in views:
        if (v.parent not in addresses or v.parent not in by_id or v.name in by_id
                or v.offset<0 or v.size<=0 or v.offset+v.size>by_id[v.parent].size):
            raise ValueError("invalid active view "+v.name)
        parent = by_id[v.parent]
        by_id[v.name] = replace(parent,name=v.name,size=v.size)
        addresses[v.name] = addresses[v.parent]+v.offset
    result = []
    for kind,left,right,hard in pairs:
        def indices(key):
            h = by_id[key]
            start = addresses[key]
            if kind=="i":
                if h.kind!="code":
                    raise ValueError("I-cache requires executable symbols")
                return lines_of(start,h.size)
            if kind!="d" or h.space!="rdram":
                raise ValueError("unsupported cache")
            return {i%sets for i in range(start//line_bytes,(start+h.size-1)//line_bytes+1)}
        count = len(indices(left)&indices(right))
        result.append(dict(kind=kind,left=left,right=right,hard=hard,lines=count))
    return result


def select(wave, homes, programs, *, pairs=(), line_bytes=16, sets=512,
           exclusions=(), limit=128, prepaid=False, views=(), layouts=(), precision=None, resident_pages=(),
           occupied=None):
    """Enumerate legal linked variants. Never synthesize a movable code address."""
    if occupied is not None:
        # Opt in explicitly. The original precision-only path keeps its ABI.
        from .joint_physical import select as select_physical
        if precision is None:
            raise ValueError("physical placement requires Precision envelopes")
        _,plan,detail=select_physical(wave, homes, programs, precision, occupied=occupied,
            pairs=pairs, line_bytes=line_bytes, sets=sets, exclusions=exclusions,
            limit=limit, prepaid=prepaid, views=views, layouts=layouts, resident_pages=resident_pages)
        return detail,plan
    if precision is not None:
        from .joint_precision import optimize
        return optimize(wave, homes, programs, precision, pairs=pairs, line_bytes=line_bytes,
                        sets=sets, exclusions=exclusions, limit=limit, prepaid=prepaid,
                        views=views, layouts=layouts, resident_pages=resident_pages)
    if limit<1 or not programs or len({h.name for h in homes})!=len(homes):
        raise ValueError("missing programs or duplicate home")
    if any(h.align<=0 or h.space not in ("rdram","dmem") or h.kind not in ("code","data")
           for h in homes):
        raise ValueError("invalid home geometry")
    if prepaid and (len(programs)!=1 or programs[0].compute):
        raise ValueError("aggregate page costs require a single measured image")
    if any(h.kind=="code" and h.choices!=(h.existing,) for h in homes):
        raise ValueError("bind code by complete linked alternative")
    # A linker may permit only complete tuples of symbol addresses.
    # Enumerate these directly so impossible hybrids never spend the budget.
    grouped = set(layouts[0]) if layouts else set()
    if any(set(row)!=grouped for row in layouts) or not grouped<={h.name for h in homes}:
        raise ValueError("invalid linked symbol set")
    if any(row[h.name] not in h.choices for row in layouts for h in homes if h.name in grouped):
        raise ValueError("unadmitted linked address")
    alternatives = (candidate for row in layouts or ({},)
                    for candidate in product(programs,*(
                        (row[h.name],) if h.name in grouped else h.choices for h in homes)))
    cache, best, trials = {}, None, []
    for program,*chosen in islice(alternatives,limit):
        addr = {h.name:a for h,a in zip(homes,chosen)}
        if (len(program.uses)!=len(wave.requests) or
                program.compute and len(program.compute)!=len(wave.requests)):
            raise ValueError("missing command binding")
        if any(a%h.align or a<0 or h.size<=0 or a+h.size>2**32 or
               any(h.space==space and a<end and lo<a+h.size for space,lo,end in exclusions)
               for h,a in zip(homes,chosen)):
            continue
        edges = conflicts(homes,addr,pairs,line_bytes,sets,views)
        if any(e["lines"] and e["hard"] for e in edges):
            continue
        if program not in cache:
            actions = page_actions(program, resident_pages)
            extra = [0]*len(wave.requests)
            if not prepaid:
                for r in actions:
                    extra[r["request"]]+=r["ticks"]
            prices = dict(wave.model.event_prices)
            for i,r in enumerate(wave.requests):
                key = r.consumers[0]
                base = program.compute[i] if program.compute else prices[key].value
                if extra[i] or program.compute:
                    prices[key] = Quantity(base+extra[i],"cp0_tick","model","compute + halted IMEM")
            variant = replace(wave,model=replace(wave.model,event_prices=prices))
            plan,serial,_ = guest.plan(variant,refine=False)
            cache[program] = variant,plan,serial,actions
        variant,plan,serial,actions = cache[program]
        buffers = [placement.Buffer(h.name,h.size,h.align,h.birth or wave.entry,
                    h.release or wave.boundary,fixed_address=addr[h.name]) for h in homes]
        spaces = {h.name:h.space for h in homes}
        # RAM packet leases share the CPU address domain. The cart is
        # checked by the original joint verifier in plan and emit.
        for r in plan.reservations:
            if r.space=="rdram":
                buffers.append(placement.Buffer(r.id,r.size,1,r.acquire,r.release,fixed_address=r.address))
                spaces[r.id]="rdram"
        try:
            placement.verify_joint_placement(plan.graph,{},plan.witness,buffers,
                {"rdram":2**32,"imem":4096,"dmem":4096},
                {b.name:b.fixed_address for b in buffers},event_prices=plan.event_prices,
                memory_spaces=spaces)
        except ValueError as exc:
            if "timed live address alias" in str(exc):
                continue
            raise
        score = (plan.result.makespan,sum(e["lines"] for e in edges),
                 sum(a!=h.existing for h,a in zip(homes,chosen)))
        trials.append((program.name,chosen,score))
        if best is None or score<best[0]:
            best = score,variant,plan,serial,program,actions,addr,edges
    if best is None:
        raise ValueError("no admitted choice in bounded search")
    score,variant,plan,serial,program,actions,addr,edges = best
    rows = guest.emit(variant,plan)
    for page in program.pages:
        backing = next((h for h in homes if h.name==page.backing),None)
        if backing and (backing.space!="rdram" or addr[page.backing]%8 or backing.size<page.size):
            raise ValueError("invalid instruction backing")
    # Validate original service prices and lifetime dependencies again through
    # Sim's shared schedule checker. Keep the causal action-to-use mapping.
    timeline = replace(variant.model,graph=plan.graph,event_prices=plan.event_prices,
                       bindings={**plan.bindings,**variant.model.bindings}).replay(witness=plan.witness)
    if timeline["makespan_ticks"]!=score[0]:
        raise ValueError("replay mismatch")
    uses = [dict(request=i,first=asdict(plan.witness[t.consumers[0]]),
                 release=asdict(plan.witness[t.events["ram_release"]])) for i,t in enumerate(plan.transfers)]
    return dict(program=program.name,score=score,serial=serial.result.makespan,
                candidates=trials,bounded=next(alternatives,None) is not None,
                homes=[dict(id=h.name,space=h.space,existing=h.existing,
                            address=addr[h.name],size=h.size,
                            **(dict(birth=h.birth,release=h.release) if h.birth or h.release else {}))
                       for h in homes],
                conflicts=edges,pages=catalog(program),visits=actions,
                prepaid=prepaid,actions=rows,uses=uses),plan


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
