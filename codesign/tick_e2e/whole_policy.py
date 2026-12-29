"""Compose checked Tick waves, with guarded branches at live admissions."""
from dataclasses import dataclass, replace
from codesign.tick_e2e import joint_guest as guest, joint_horizon as horizon, joint_ring
from codesign.tick_e2e import shape_placement as slots
from codesign.tick_e2e import joint_placement as placement
from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.pipeline_prices import bind_services
from codesign.tick_e2e.workload import ModelWorkload


def bind_wave_services(wave, *, build_id, measured, traces):
    """Bind exact consumer scopes before the producer compares schedules.

    Request transport prices and launch costs are still supplied by the wave
    builder. Its generated SD/PI events do not yet exist in the input graph.
    Also usable before selectors that take a Wave directly.
    """
    priced = bind_services(wave.model, build_id=build_id, measured=measured, traces=traces)
    return replace(wave, model=priced.workload), priced.coverage


def solve_wave_with_services(wave, *, build_id, measured, traces, early=True):
    """Run the ordinary V6 wave solve and return its selected plan, rows and coverage."""
    wave, coverage = bind_wave_services(wave, build_id=build_id, measured=measured, traces=traces)
    selected, rows = solve_wave(wave, early=early)
    return selected, rows, coverage


def solve_wave(wave, *, early=True, ring_issue="auto", early_mask=None, collector=None):
    """Produce executable rows. Explicit masks keep both linked landings."""
    selected_mask = None
    if early_mask is not None:
        if not early or ring_issue != "auto":
            raise ValueError("explicit rolling PI mask conflicts with issue controls")
        wave, selected_mask = joint_ring.select_issue(wave, early_mask)
        if selected_mask:
            ring_issue = "lookahead"
    if not early and ring_issue != "auto":
        raise ValueError("conflicting issue controls")
    p, base, _ = guest.plan(wave, refine=False, ring_issue=ring_issue)
    selected = p
    if not early:
        selected = base if wave.ring or not wave.eligible else guest.matched_serial(wave,p)
        wave = replace(wave,eligible=frozenset())
    rows = guest.emit(wave, selected)
    if selected_mask is not None and joint_ring.advanced_ordinals(rows) != selected_mask:
        raise ValueError("rolling PI actions differ from selected mask")
    replay = replace(wave.model, graph=selected.graph, event_prices=selected.event_prices,
                     bindings=selected.bindings).replay(witness=selected.witness)
    if replay["makespan_ticks"] != selected.result.makespan:
        raise ValueError("witness mismatch")
    if collector is not None:
        collector(selected)
    return selected, [list(row) for row in rows]


def cuts(start, length, unit, capacity):
    """Relative payload and absolute backing cuts under a single landing grant."""
    if min(unit, length) <= 0 or start < 0 or capacity < unit:
        raise ValueError("missing storage")
    cursor = 0
    while cursor < length:
        sector, skip = divmod(start+cursor, unit)
        n = min(length-cursor, capacity//unit*unit-skip)
        yield cursor, sector, skip, n, (n+skip+unit-1)//unit
        cursor += n


def record(wave, *, early=True, ring_issue="auto", early_mask=None):
    p, actions = solve_wave(wave, early=early, ring_issue=ring_issue, early_mask=early_mask)
    addr = {a.id:a.address for a in p.reservations}
    requests = []
    for t in p.transfers:
        b = t.band
        requests.append(dict(role=b.role, row=getattr(b,"row",0), lba=getattr(b,"lba",None),
                             sectors=b.sd_sectors, valid_bytes=b.valid_bytes, pi_bytes=b.pi_bytes,
                             cart=addr[t.cart], ram=addr[t.ram], skip=b.pi_offset, offset=0))
    return dict(requests=requests, actions=actions, ticks=p.result.makespan)


@dataclass(frozen=True)
class Branch:
    """An admitted ordered batch. Branch on actual acknowledged owners per member."""
    layer: int
    admission: str
    hit: tuple
    miss: tuple
    count: int
    rank_weights: tuple  # expected uses per rank per traversal, in caller units


def pipeline(steps):
    """Compile the control spine without routed identities or token observations."""
    sequence = []
    seen = set()
    for item in steps:
        if isinstance(item,Branch):
            if (not sequence or sequence[-1].get("call") != item.admission or
                    not item.hit or not item.miss or item.count < 1 or
                    item.layer in seen or min(item.rank_weights,default=0)<0):
                raise ValueError("invalid or early conditional")
            seen.add(item.layer)
            sequence.append(dict(layer=item.layer,admission=item.admission,count=item.count,
                                 on_ready=list(item.hit),on_miss=list(item.miss)))
        else:
            sequence.append(dict(call=item))
    return sequence


def expand(step, live, ready):
    """Single-boundary runtime contract. ready must contain complete acknowledged keys."""
    if len(live)!=step["count"] or len(set(live))!=len(live):
        raise ValueError("incomplete admission")
    for key in live:
        owner = (step["layer"],key)
        for group in step["on_ready" if owner in ready else "on_miss"]:
            yield owner, group


def _ahead(g):
    at = {(j,op):i for i,(j,op,_,_) in enumerate(g["actions"])}
    return sum(at[j,"PI_ISSUE"] < at[j-1,"USE"] for j in range(1,len(g["requests"])))


def score(steps, groups, grant, model, control, repeats, scale, contention, pin):
    table = {g["id"]:g for g in groups}
    if len(table) != len(groups):
        raise ValueError("duplicate group")
    def cost(name):
        g = table[name]
        if type(g["ticks"]) is not int or g["ticks"] <= 0:
            raise ValueError("unpriced scheduled group")
        return g["ticks"] + contention*_ahead(g)
    values = {}
    cold = 0
    for step in steps:
        if not isinstance(step,Branch):
            cold += cost(step)
            continue
        hit, miss = (sum(map(cost,keys)) for keys in (step.hit,step.miss))
        if sum(step.rank_weights)>step.count*scale:
            raise ValueError("rank mass exceeds live count")
        cold += step.count*miss
        values[step.layer] = [repeats*(miss-hit)*w for w in step.rank_weights]
    doc, audit = slots.compile_slots(model,grant,values,incumbent=control,pin=pin)
    saving = slots.check(model,grant,values,doc)
    return doc, audit, cold*scale*repeats-saving


def seal(steps, options, *, model, grant, control, windows, repeats, prefix_ticks,
         scale, seconds, contention=0, lock=False):
    """Compare complete executable alternatives. First option + existing slots is incumbent.

    Score in scaled ticks. All transfers close at group boundaries. Retention
    holds from prompt publication through final handback, independent of STOP.
    """
    if repeats<1 or scale<1 or min(prefix_ticks,contention,seconds)<0:
        raise ValueError("invalid horizon inputs")
    spine = pipeline(steps)
    rows, candidates = [], []
    for i,(label,groups) in enumerate(options):
        for pin in ((True,False) if i==0 and not lock else (lock,)):
            doc, pack, ticks = score(steps,groups,grant,model,control,repeats,scale,contention,pin)
            issues = [bool(_ahead(g)) for g in groups]
            rows.append(dict(label=label,windows=windows,issues=issues,early=any(issues),
                             metrics={},wall=ticks+prefix_ticks*scale,packing=pack["status"],
                             slots=len(doc["slots"])))
            candidates.append((groups,doc))
    if not rows:
        raise ValueError("no incumbent")
    audit = horizon.select_rows(rows,{"wall":1},seconds)
    groups, doc = candidates[audit["index"]]
    return dict(sequence=spine,groups=groups,placement=doc,selection=audit,
                scale=scale,repeats=repeats,prefix_ticks=prefix_ticks,contention=contention)


def verify_path(policy, model, grant, live_steps):
    """Independent Tick replay of the admitted projection, with static outer leases."""
    events, prices, bindings = [], {}, {}
    def add(name, ticks, meta):
        prev = (events[-1].id,) if events else ()
        events.append(Event(name,"closed",prev,("cursor",) if ticks else (),
                            "whole",name if ticks else None))
        if ticks:
            prices[name] = Quantity(ticks,"cp0_tick","model","closed checked wave")
        bindings[name] = meta
    add("publish",policy["prefix_ticks"],{})
    groups = {g["id"]:g for g in policy["groups"]}
    for token, observations in enumerate(live_steps):
        for i, step in enumerate(policy["sequence"]):
            if "call" in step:
                path = [(None,step["call"])]
            else:
                route, owners = observations[step["layer"]]
                path = expand(step,route,owners)
            for j,(owner,name) in enumerate(path):
                g = groups[name]
                if owner and owner[0] != g["layer"]:
                    raise ValueError("cross-layer demand")
                add(f"{token}.{i}.{j}.{name}",g["ticks"]+policy["contention"]*_ahead(g),
                    {"group":name,"owner":owner})
    add("handback",0,{})
    work = ModelWorkload(Graph(tuple(events),complete=True),prices,"whole",bindings)
    count, base = slots.unpack(policy["placement"])
    pools,_ = slots._inputs(model,grant,{x["layer"]:[0]*x["experts"] for x in model["expert_layers"]})
    specs = placement.objects(pools,count)
    holds = {k:("publish","handback") for k in base}
    end = placement.verify_lifetimes(work,specs,base,holds)
    if end != work.replay()["makespan_ticks"]:
        raise ValueError("path mismatch")
    return bindings,end


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
