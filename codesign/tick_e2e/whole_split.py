"""Retained cold fills with either compound reads or independent transfer edges."""
from dataclasses import replace
from codesign.tick_e2e import joint_horizon, whole_policy


def exposed_cold_sd(service, predecessor_use, *, early):
    """Exposed ticks for one SD post around an ordered consumer.

    Early means after the preceding PI joins/restores and before USE.
    The next READY follows RELEASE. Service and USE start on the same model
    boundary; callers account for publication and observation separately.
    """
    if (type(early) is not bool or any(type(n) is not int or n < 0
                                      for n in (service, predecessor_use))):
        raise ValueError("invalid split overlap price")
    return max(0, service - predecessor_use) if early else service


def check(actions, n):
    """Independent check of one split cursor with a single reusable landing."""
    names = ("SD_ISSUE","SD_READY","PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE","KEEP")
    progress = [0]*n
    next_id = dict.fromkeys(names,0)
    pending = ticket = landing = None
    early = 0
    for j,op,c,r in actions:
        if (not 0<=j<n or j!=c or r!=0 or progress[j]>=len(names)
                or names[progress[j]]!=op or j!=next_id[op]):
            raise ValueError("wrong source, landing or action order")
        if op=="SD_ISSUE":
            if (ticket is not None or pending is not None or
                    (j and progress[j-1] not in (4,6))):
                raise ValueError("post before restore or while a command is pending")
            early += int(landing is not None)
            pending = j
        elif op=="SD_READY":
            if pending!=j or ticket is not None or landing is not None:
                raise ValueError("status before release")
            pending = None
        elif op=="PI_ISSUE":
            if pending is not None or ticket is not None or landing is not None:
                raise ValueError("PI before READY or landing reuse")
            ticket = j
        elif op=="PI_JOIN_RESTORE":
            if ticket!=j:
                raise ValueError("unmatched PI")
            ticket,landing = None,j
        elif op in ("USE","RELEASE"):
            if landing!=j:
                raise ValueError("no joined payload")
            if op=="RELEASE":
                landing = None
        elif next_id["RELEASE"]!=n:
            raise ValueError("publication before final release")
        progress[j] += 1
        next_id[op] += 1
    if not n or progress!=[len(names)]*n:
        raise ValueError("incomplete cold schedule")
    return early


def select(wave, *, split_capable, cart_states, extra_post, seconds):
    """Compare matched addresses and service. State budget limits the guest cursor,
    never the storage required to keep the complete object. The compound reader
    uses one fresh cursor per packet and keeps payloads in the same outer lease.
    """
    n = len(wave.requests)
    if (not n or len(wave.grants["rdram"].windows)!=1 or
            type(split_capable)!=bool or type(cart_states)!=int or cart_states<1 or
            type(extra_post)!=int or extra_post<0 or seconds<0):
        raise ValueError("invalid split grant or service")
    rows = []
    plans = []
    for split in (False,True):
        if split and (not split_capable or n>cart_states or not wave.eligible):
            break
        w = replace(wave,eligible=wave.eligible if split else frozenset(),
                    setup={k:replace(q,value=q.value+(extra_post if split else 0))
                           for k,q in wave.setup.items()})
        p,actions = whole_policy.solve_wave(w)
        early = check(actions,n)
        if not split and early:
            raise ValueError("compound incumbent advanced")
        rows.append(dict(windows=w.grants["rdram"].windows,early=bool(early),
                         issues=[bool(early)],wall=p.result.makespan,metrics={},
                         backend="split" if split else "compound",posts=early))
        plans.append(actions if split else [])
    audit = joint_horizon.select_rows(rows,{"wall":1},seconds)
    # Every legal row already passed Tick replay and the action checker.
    # The selector's fallback index is not evidence of a better schedule.
    picked = audit["index"]
    if audit["status"] in ("UNKNOWN", "FEASIBLE"):
        audit["index"] = min(range(len(rows)), key=lambda i: rows[i]["wall"])
    audit["solver_index"] = picked
    audit["recovered_ticks"] = rows[picked]["wall"] - rows[audit["index"]]["wall"]
    return plans[audit["index"]],audit


def split_counts(chunks, trials, *, prefix="split_"):
    """Per-template ticks. The complete chunk table has zero residual gap.

    Joint bounds cover distinct regions, once each, before fanout scaling.
    A bound is not an observed saving or evidence that another solution exists.
    """
    rows = [*chunks, *trials]
    out = {}
    for status in ("UNKNOWN", "FEASIBLE"):
        key = prefix + status.lower()
        out[key] = sum(r["status"] == status for r in rows)
        out[key+"_recovered_ticks"] = sum(r["recovered_ticks"] for r in chunks
                                           if r["status"] == status)
        out[key+"_gap_bound"] = sum(r["ticks"] - r["lower_bound"] for r in trials
                                    if r["status"] == status)
    return out


from . import token_boundaries, token_cpsat as cp
from .event_ir import Graph, Lease
from .verify_schedule import Interval
from .whole_token import Joined
from .workload import ModelWorkload


def _runs(tasks, links, cap):
    """Pack whole compiler chunks. Never cross an unadmitted reader boundary."""
    seen, remaining, runs = set(), set(links), []
    prior, end, offset = None, 0, 0
    for name, first, wave in tasks:
        n = len(wave.requests)
        change = name != prior
        if change:
            if not name or name in seen:
                raise ValueError("noncontiguous cold group")
            seen.add(name)
            end = 0
        if first != end or not 1 <= n <= cap:
            raise ValueError("missing packet or insufficient cursor capacity")
        allowed = not change or (prior, name) in remaining
        remaining.discard((prior, name))
        if not runs or not allowed or runs[-1]["count"] + n > cap:
            runs.append(dict(first=offset, count=0))
        runs[-1]["count"] += n
        prior, end, offset = name, first+n, offset+n
    if remaining or not runs:
        raise ValueError("empty or nonadjacent cold handoff")
    return runs


def _joint_graph(tasks, runs, second):
    """Import checked chunk witnesses, preserving user prices and last-use arcs."""

    primary = tasks[0][2].grants["rdram"]
    if len(primary.windows) != 1:
        raise ValueError("expected one incumbent landing")
    if second is not None:
        a, b = primary.windows[0]
        if len(second.windows) != 1 or any(a < y and x < b for x, y in second.windows):
            raise ValueError("overlapping or invalid second landing")
    events, prices, bindings, clock, deps = {}, {}, {}, {}, {}
    reservations, switches, chunks, packets = [], [], [], []
    image = tasks[0][2].requests[0].band.image
    starts = {r["first"] for r in runs}
    at = 0
    for index, (name, first, w) in enumerate(tasks):
        if (w.grants["rdram"] != primary or w.carry or w.ring or w.assembly or w.pages
                or w.cache or w.policy.mode != "fixed" or any(
                    r.band.image != image or r.band.pi_offset or r.band.pi_bytes != r.band.sd_bytes
                    or not r.consumers or r.id not in w.setup for r in w.requests)):
            raise ValueError("expected retained whole-sector split tasks on one link")
        p, rows = whole_policy.solve_wave(w)
        early = check(rows, len(w.requests))
        chunks.append(dict(id=name, first=first, count=len(w.requests),
                           backend="split" if early else "compound", actions=rows if early else []))
        def key(k):
            return f"{index}/{k}"
        for e in p.graph.events:
            k = key(e.id)
            events[k] = replace(e, id=k, reads=tuple(map(key,e.reads)), writes=tuple(map(key,e.writes)),
                                service_ref=k if e.service_ref else None)
            deps[k] = set(map(key, e.prerequisites))
            if e.service_ref:
                prices[k] = p.event_prices[e.id]
            stamp = p.witness[e.id]
            clock[k] = Interval(at+stamp.start, at+stamp.end)
        at += p.result.makespan
        placed = {r.id:r for r in p.reservations}
        for t in p.transfers:
            i = len(packets)
            if i in starts:
                base = i
            slot = (i-base)%2 if second is not None else 0
            cart, ram = placed[t.cart], placed[t.ram]
            if (t.mode != "fill" or not cart.retained or ram.retained or cart.address % 512
                    or cart.size != t.band.sd_bytes or ram.size != t.band.pi_bytes):
                raise ValueError("not a retained SD to cart to PI transfer")
            if slot:
                address = second.windows[0][0]
                if not second.permits(address, ram.size):
                    raise ValueError("second landing cannot hold packet")
                ram = replace(ram, address=address, range=second.bounds(address, ram.size))
            for r in (cart, ram):
                reservations.append(replace(r, id=key(r.id), acquire=key(r.acquire),
                                            ready=key(r.ready), release=key(r.release)))
            for u in t.consumers:
                if prices[key(u)] != w.model.event_prices[u]:
                    raise ValueError("lost priced user")
                bindings[key(u)] = w.model.bindings.get(u, {})
            ids = {k:key(v) for k,v in t.events.items()}
            post, use = key(t.id+".post"), key(t.consumers[0])
            ready, issue, join = (ids[k] for k in ("sd_ready","pi_issue","pi_join"))
            if i:
                prev, prev_use, _, _ = packets[-1]
                release = prev["ram_release"]
                # Submission can only follow the previous boot restore. A
                # reader change also drains its entire publication group.
                deps[post].add(prev["ram_ready"])
                if i in starts:
                    deps[post].add(prev["cart_release"])
                eligible = i not in starts and (t is p.transfers[0] or t.id in w.eligible)
                advanced = post in deps[prev_use]
                if not advanced:
                    deps[post].add(release)
                if eligible:
                    switches.append(cp.Switch(("sd",i), ((release,post),),
                                              ((post,prev_use),), advanced,
                                              ((post,ids["sd_issue"]),)))
                elif advanced:
                    raise ValueError("advanced across a closed boundary")
                # One SD command, one PI ticket. A second independent
                # landing can start PI before USE, never join before SP release.
                deps[ready].add(release)
                deps[issue].add(release)
                deps[join].add(release)
                if eligible and second is not None:
                    switches.append(cp.Switch(("pi",i), ((release,ready),(release,issue)),
                                              ((ready,prev_use),), False, ((ready,issue),)))
                if i >= 2:
                    deps[issue].add(packets[-2][0]["ram_release"])
            packets.append((ids, use, post, slot))
    ranges = sorted(r.range for r in reservations if r.space == "cart")
    if any(a < b for (_,b),(a,_) in zip(ranges,ranges[1:])):
        raise ValueError("retained cartridge alias")
    # A compiler chunk commit inside a run is private. All cart leases
    # survive through the run's terminal KEEP, including on early SD.
    for run in runs:
        first = run["first"]
        last = first + run["count"] - 1
        commit = packets[last][0]["cart_release"]
        for i in range(first,last+1):
            old = packets[i][0]["cart_release"]
            if old != commit:
                deps[commit].add(old)
                r = reservations[2*i]
                reservations[2*i] = replace(r, release=commit)
    leases = tuple(Lease(r.id.rsplit("@",1)[0], 0, r.acquire, r.release) for r in reservations)
    graph = Graph(tuple(replace(e, prerequisites=tuple(sorted(deps[k]))) for k,e in events.items()),
                  leases, complete=True)
    model = ModelWorkload(graph, prices, "cold", bindings)
    token = Joined(model, clock, tuple(reservations), {}, (), (), {}, {})
    token.verify(clock)
    return token, switches, packets, chunks


def _export(runs, packets, choices, witness):
    """Only the two explicit advance points can change the FIFO program."""
    for run in runs:
        start, n = run["first"], run["count"]
        rows = []
        def emit(j, op):
            rows.append([j, op, j, packets[start+j][3]])
        for j in range(n):
            i = start+j
            ids, use, post, slot = packets[i]
            ahead = choices.get(("sd",i), False)
            pi = choices.get(("pi",i), False)
            if pi and (not ahead or slot == packets[i-1][3]):
                raise ValueError("PI before admission or landing release")
            if witness[post].end != witness[ids["sd_issue"]].start:
                raise ValueError("delayed SD launch")
            if not ahead:
                emit(j,"SD_ISSUE")
            if not pi:
                emit(j,"SD_READY")
                emit(j,"PI_ISSUE")
            emit(j,"PI_JOIN_RESTORE")
            if j+1 < n and choices.get(("sd",i+1)):
                emit(j+1,"SD_ISSUE")
                if choices.get(("pi",i+1)):
                    emit(j+1,"SD_READY")
                    emit(j+1,"PI_ISSUE")
            emit(j,"USE")
            emit(j,"RELEASE")
        for j in range(n):
            emit(j,"KEEP")
        if all(row[3] == 0 for row in rows):
            check(rows,n)
        run["actions"] = rows


def joint(tasks, *, cart_states=32, links=(), second=None, seconds=1, user_prices=None):
    """One admitted cold stream. Links are legal adjacent group-name pairs.

    A second, independently linked Grant explicitly opts into a future
    two-ticket-state ABI (one held result and one outstanding PWD0).
    Setup must already include any common submission cost. Keep the original
    compiled chunks on ties and timeout. Optional user_prices is replay only,
    one sequence of chunk-local consumer tick maps per scenario.
    """
    if type(cart_states) is not int or not 1 <= cart_states <= 255:
        raise ValueError("invalid cart cursor capacity")
    tasks = tuple(tasks)
    runs = _runs(tasks, links, cart_states)
    token, switches, packets, chunks = _joint_graph(tasks, runs, second)
    def eager(t):
        stamps = {}
        token_boundaries._floor(t, fixed=True, stamps=stamps)
        return replace(t, witness=stamps)
    # Normalize temporary serial replay fences on both sides. The original
    # executable chunk stream remains the fallback, on the primary landing.
    raw = token.verify(token.witness)
    token = eager(token)
    baseline = token.verify(token.witness)
    s = cp.solve(token, switches, seconds=seconds)
    if (s.status not in ("UNKNOWN", "FEASIBLE", "OPTIMAL") or
            s.baseline != baseline or not 0 <= s.lower_bound <= baseline):
        raise ValueError("inconsistent cold incumbent or bound")
    result = dict(status=s.status, chunks=chunks, runs=[], abi="tick-split-v1",
                  control=s.baseline, verified_chunks=raw, ticks=s.baseline,
                  lower_bound=s.lower_bound, savings=0,
                  early_sd=sum(check(c["actions"], c["count"]) for c in chunks if c["actions"]))

    def compare_users(chosen):
        # Reprice fixed FIFO orders without changing the template or using
        # future occupancy to decide an issue. Preserve the original order
        # of resource claims while rebuilding the earliest verified witness.
        def replay(plan, values):
            prices, clock = dict(plan.model.event_prices), dict(plan.witness)
            if values.keys() != plan.model.bindings.keys():
                raise ValueError("expected one price per admitted consumer")
            for k, ticks in values.items():
                if type(ticks) is not int or ticks <= 0:
                    raise ValueError("invalid replay service")
                prices[k] = replace(prices[k], value=ticks)
                clock[k] = Interval(clock[k].start, clock[k].start+ticks)
            trial = eager(replace(plan, model=replace(plan.model, event_prices=prices),
                                  witness=clock))
            return trial.verify(trial.witness)
        for case in user_prices:
            if len(case) != len(tasks):
                raise ValueError("replay must cover every chunk")
            values = {f"{i}/{k}":v for i, row in enumerate(case) for k,v in row.items()}
            control = replay(token, values)
            ticks = control if chosen is token else replay(chosen, values)
            yield dict(control=control, ticks=ticks, savings=control-ticks)

    if s.status == "UNKNOWN" or s.ticks >= baseline:
        if user_prices is not None:
            result["replays"] = list(compare_users(token))
        return result
    deps, initial = cp._edges(token.model.graph, switches)
    if s.choices.keys() != initial.keys() or any(type(x) is not bool for x in s.choices.values()):
        raise ValueError("unexpected cold switches")
    graph = cp._project(token.model.graph, deps, switches, s.choices)
    selected = eager(replace(token, model=replace(token.model, graph=graph)))
    ticks = selected.verify(selected.witness)
    if not s.lower_bound <= ticks <= s.ticks:
        raise ValueError("eager cold replay outside solver bounds")
    if any(selected.witness[a].end != selected.witness[b].start
           for sw in switches for a,b in sw.launch):
        raise ValueError("delayed controller launch")
    _export(runs, packets, s.choices, selected.witness)
    if user_prices is not None:
        result["replays"] = list(compare_users(selected))
    return dict(result, ticks=ticks, runs=runs, savings=s.baseline-ticks,
                early_sd=sum(v for (kind,_),v in s.choices.items() if kind == "sd"),
                abi="split-run-1" if second is None else "split-run-2")


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
