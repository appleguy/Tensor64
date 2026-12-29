"""Price ordered, admitted calls on one drained controller with whole_policy."""
from collections import Counter
from dataclasses import asdict, replace

from codesign.tick_e2e import joint_horizon, joint_ring, whole_policy
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e.workload import ModelWorkload


def compose(streams):
    """Concatenate actual witnesses, keeping physical resources unrenamed.

    The outer session is already open. A drain joins all events, including
    page acknowledgments and RAM final users. No fixed cost for that cut is
    invented. Dictionary prefixes are relative to this admission.
    """
    events = [Event("admission","admitted",(),(),"batch")]
    prices, bindings = {}, {}
    clock = {"admission": Interval(0,0)}
    leases = []
    barrier, at = "admission", 0
    for i, (owner, p) in enumerate(streams):
        prefix = f"{i}/"
        def name(k):
            return prefix+k
        children = set()
        for e in p.graph.events:
            children.update(e.prerequisites)
            identity = name(e.id)
            events.append(replace(e,id=identity,prerequisites=tuple(map(name,e.prerequisites)) or
                                  (barrier,), reads=tuple(map(name,e.reads)),
                                  writes=tuple(map(name,e.writes)),
                                  service_ref=identity if e.service_ref else None))
            if e.service_ref:
                prices[identity] = p.event_prices[e.id]
            stamp = p.witness[e.id]
            clock[identity] = Interval(at+stamp.start,at+stamp.end)
            if e.id in p.bindings:
                bindings[identity] = (owner,p.bindings[e.id])
        leases.extend(Lease(name(x.region),x.generation,name(x.acquire),name(x.release))
                      for x in p.graph.leases)
        ends = tuple(name(e.id) for e in p.graph.events if e.id not in children)
        barrier = name("drained")
        events.append(Event(barrier,"drain",ends,(),"batch"))
        at += p.result.makespan
        clock[barrier] = Interval(at,at)
    model = ModelWorkload(Graph(tuple(events),tuple(leases),complete=True), prices,
                          "batch", bindings)
    if model.replay(witness=clock)["makespan_ticks"] != at:
        raise ValueError("composed witness disagrees")
    return model,clock,at


def price_batch(members, *, first, depth, exclusions=()):
    """members = [(owner, (Wave,...)), ...] in admitted consumer order."""
    streams, calls = [], []
    controller = None
    totals = Counter()
    layout = None
    if not members or len({key for key,_ in members})!=len(members):
        raise ValueError("incomplete or duplicate admission")
    for owner, waves in members:
        if not waves:
            raise ValueError("empty stream")
        for wave in waves:
            ram = wave.grants["rdram"].windows
            if layout is not None and layout != ram:
                raise ValueError("changed landing grant")
            layout = ram
            r = wave.ring
            if r:
                if not r.split_pi or not 0 < depth <= r.depth:
                    raise ValueError("unsupported rolling credit")
                identity = (r.aperture,r.descriptor,r.stride,r.guard,wave.grants["cart"])
                if controller is not None and controller != identity:
                    raise ValueError("controller changed within admission")
                controller = identity
                occupied = [r.descriptor,*((a-r.guard,b+r.guard) for a,b in wave.grants["cart"].windows)]
                if any(a<y and x<b for a,b in occupied for x,y in exclusions):
                    raise ValueError("held storage overlaps queue")
                wave = replace(wave,ring=replace(r,depth=depth,managed=True,close=False,first=first))
            elif not wave.carry:
                raise ValueError("missing published owner")
            p, actions = whole_policy.solve_wave(wave)
            streams.append((owner,p))
            peak = 0
            if r:
                peak = joint_ring.verify(wave,p,actions)
                first += len(wave.requests)
            elif p.traffic.sd_calls:
                raise ValueError("miss in resident stream")
            calls.append(dict(owner=owner,actions=actions,peak=peak,until=first,
                              demand=[asdict(x.band) for x in p.transfers],
                              ticks=p.result.makespan))
            totals.update(pi_bytes=p.traffic.pi_bytes,sd_bytes=p.traffic.sd_bytes,
                          posts=p.traffic.sd_calls,pi_calls=p.traffic.pi_calls)
            if r:
                # Wait from previous callback to READY sampling, excluding poll.
                last = 0
                for j,op,_,_ in actions:
                    x = p.transfers[j]
                    e = x.events
                    if op=="SD_READY":
                        totals["ready_wait"] += p.witness[e["sd_ready"]].start-last
                    if op=="PI_ISSUE":
                        last = p.witness[e["pi_issue"]].start
                    else:
                        key = {"SD_ISSUE":x.id+".post","SD_READY":e["sd_ready"],
                               "PI_JOIN_RESTORE":e["pi_join"],"USE":x.consumers[0],
                               "RELEASE":e["ram_release"]}[op]
                        last = p.witness[key].end
    model,clock,ticks = compose(streams)
    for e in model.graph.events:
        for unit in e.resources:
            totals[unit] += clock[e.id].end-clock[e.id].start
    return dict(depth=depth,windows=layout,wall=ticks,metrics=dict(totals),calls=calls,
                issues=[x["peak"]>1 for x in calls],early=any(x["peak"]>1 for x in calls))


def choose(rows, *, seconds):
    """Row zero is the verified incumbent within the supplied admission."""
    if not rows or seconds<0:
        raise ValueError("missing queue profile")
    def demand(row):
        payload = [(x["owner"],x["until"],x["demand"],sorted(tuple(a) for a in x["actions"]
                   if a[1] in ("USE","SD_ISSUE"))) for x in row["calls"]]
        return (row["windows"],payload,tuple(row["metrics"][k] for k in
                ("posts","sd_bytes","pi_bytes","pi_calls")))
    baseline = demand(rows[0])
    if any(demand(row)!=baseline for row in rows):
        raise ValueError("incomparable admission")
    return joint_horizon.select_rows(rows,{"wall":1},seconds)


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
