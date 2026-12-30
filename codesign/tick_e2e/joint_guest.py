"""Bounded joint schedule and action lowering for an admitted ordered workload."""
from dataclasses import dataclass, replace
from ortools.sat.python import cp_model
from codesign.tick_e2e import joint_residency as jr, horizon_residency as hz
from codesign.tick_e2e import layer_serial as serial
from codesign.tick_e2e.cpsat import ScheduleResult
from codesign.tick_e2e.event_ir import Event
from codesign.tick_e2e import joint_pages, joint_assembly, joint_ring, joint_cache
from codesign.tick_e2e.workload import ModelWorkload


@dataclass(frozen=True)
class Wave:
    model: ModelWorkload
    requests: tuple
    grants: dict
    carry: tuple
    policy: jr.Policy
    # Request IDs eligible to start during their predecessor's consumer.
    eligible: frozenset
    setup: dict
    entry: str = "entry"
    boundary: str = "done"
    known: tuple = ("route",)
    pages: joint_pages.Pages | None = None
    assembly: joint_assembly.Assembly | None = None
    ring: joint_ring.Ring | None = None
    cache: joint_cache.WaveCache | None = None


def slot(grant, address, size):
    for i, (lo, hi) in enumerate(grant.windows):
        if lo <= address and address+size <= hi and i < 255 and grant.permits(address, size):
            return i
    raise ValueError("missing live slot")


def _resident_choices(wave, seconds):
    """Price adjacent PI starts and landing slots together for an ordered catalog.

    After PI join/restore there is one consumer chain and one free PI ticket.
    Issuing next before this chain hides min(consumer, PI) ticks. The next join
    waits for release, so only neighboring landings can be live together.
    This objective excludes SD and assumes launch cost is paid in both orders.
    The full Tick replay still decides whether to accept the candidate.
    """
    ram = wave.grants["rdram"]
    model = cp_model.CpModel()
    slots, early, savings = [], {}, []
    units = wave.requests
    if wave.assembly:
        batches = joint_assembly.groups(wave)
        by_id = {r.id:r for r in units}
        units = [by_id[keys[0]] for keys,_,_ in batches]
    for i, r in enumerate(units):
        legal = (list(batches[i][2]) if wave.assembly else
                 [j for j,(lo,_) in enumerate(ram.windows) if ram.permits(lo, r.band.pi_bytes)])
        if not legal:
            return "NO_LANDING", None
        dest = model.new_int_var_from_domain(cp_model.Domain.from_values(legal), f"landing{i}")
        slots.append(dest)
        if i and r.id in wave.eligible:
            launch = model.new_bool_var(f"early{i}")
            model.add(dest != slots[i-1]).only_enforce_if(launch)
            use = sum(wave.model.event_prices[k].value for k in units[i-1].consumers)
            savings.append(min(use, r.pi.value) * launch)
            early[r.id] = launch
    # Break first-slot symmetry without trading even one tick of service.
    model.maximize(len(ram.windows)*sum(savings) - slots[0])
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    label = solver.status_name(status)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return label, None
    if wave.assembly:
        return label, {r.id:(solver.value(dest),r.id in early and solver.boolean_value(early[r.id]))
                       for r,dest in zip(units,slots)}
    return label, {r.id:(ram.windows[solver.value(dest)][0],
                         r.id in early and solver.boolean_value(early[r.id]))
                   for r,dest in zip(wave.requests,slots)}


def candidate(wave, keep, incoming, fixed, ahead, *, choices=None, advance=False):
    """Reopen one adjacent transfer and its destination at each consumer."""
    base = wave.model.graph
    decision = wave.model.identity
    built = jr._build(base, wave.model.event_prices, wave.requests, wave.entry,
                      wave.boundary, wave.known, incoming, keep, decision, not (wave.ring and wave.ring.independent), wave.policy.groups)
    if not built:
        return None
    graph, prices, allocations, transfers, evictions, groups = built
    seed = jr._assign(allocations, wave.grants, incoming, fixed, 0, 1)
    if seed is None:
        return None
    # A catalog slot can contain several immutable offsets, a mutable slot
    # has one payload base. Never collapse unrelated retained bands to a slot.
    mutable = set()
    catalog = set()
    for r in seed:
        if r.space != "cart":
            continue
        grant = wave.grants["cart"]
        index = slot(grant,r.address,r.size)
        if r.incoming and r.retained:
            catalog.add(index)
        else:
            if r.address != grant.windows[index][0]:
                return None
            mutable.add(index)
    if mutable & catalog:
        return None
    placed = {r.id:r for r in seed}
    events = {e.id:e for e in graph.events}
    ram = wave.grants["rdram"]

    def after(name, *deps):
        event = events[name]
        events[name] = replace(event, prerequisites=jr._distinct((*event.prerequisites,*deps)))

    if wave.assembly:
        joint_assembly.bind(wave,events,placed,transfers,ahead,choices)
    previous = None
    for t in (() if wave.assembly else transfers):
        ids = t.events
        dest = placed[t.ram]
        fill = t.mode == "fill"
        overlap = bool(previous and ahead and t.id in wave.eligible)
        options = [lo for lo, hi in ram.windows if ram.permits(lo, dest.size)]
        if not options:
            return None
        addr = options[0]
        if choices is not None:
            addr, overlap = choices[t.id]
            if (fill or addr not in options or
                    (overlap and (not previous or t.id not in wave.eligible or
                                  addr == placed[previous.ram].address))):
                raise ValueError("invalid resident PI choice")
        elif overlap and not fill:
            other = placed[previous.ram].address
            addr = next((x for x in options if x != other), addr)
            overlap = addr != other
        placed[t.ram] = replace(dest, address=addr, range=ram.bounds(addr,dest.size))
        first = ids["sd_issue" if fill else "pi_issue"]
        deps = list(events[first].prerequisites)
        if fill:
            # A group eviction is atomic at the guest boundary. All old
            # subleases must retire before the first retained overwrite.
            deps.extend(r.release for r in seed if r.space=="cart" and r.incoming
                        and not r.retained and (not previous or r.address==placed[t.cart].address))
        if previous and not wave.ring:
            prior = previous.events
            deps.append(prior["ram_ready"])
            if overlap:
                after(ids["sd_ready" if fill else "pi_join"], prior["ram_release"])
                after(previous.consumers[0], t.id+".post")
            else:
                deps.append(prior["ram_release"])
        post = t.id+".post"
        price = wave.setup.get(t.id)
        if post in events:
            raise ValueError("duplicate launch event")
        events[post] = Event(post, "controller.submit", jr._distinct(deps),
                             ("cpu",) if price else (), decision, post if price else None)
        if price:
            prices[post] = price
        after(first, post)
        previous = t
    if wave.pages is not None:
        graph = joint_pages.bind(wave,graph,events,prices,placed,transfers,advance)
    if wave.ring:
        graph = joint_ring.bind(wave,graph,events,prices,placed,transfers,ahead)
    graph = replace(graph, events=tuple(events.values()))
    placements = tuple(placed.values())
    witness = serial._serial_replay(graph, prices, placements, decision)
    end = max(v.end for v in witness.values())
    mode = "RESIDENT_PI_VERIFIED" if choices is not None else (
        "EARLY_VERIFIED" if ahead else "SERIAL_VERIFIED")
    if wave.pages is not None:
        mode = "PAGE_ADVANCE" if advance else "PAGE_CONTROL"
    result = ScheduleResult(mode, witness, end, None, False)
    return serial._assemble(graph, prices, witness, result, transfers, placements,
                            evictions, groups, decision, wave.policy, wave.grants, wave.carry)


def _bind_cache(wave, result):
    if wave.cache is None or result is None:
        return result
    cache_plan = joint_cache.bind_wave(wave, result, emit(wave, result))
    return replace(result, cache_plan=cache_plan)


def emit_cache(wave, result):
    """Recheck the cache sidecar before lowering it alongside guest actions."""
    if result.cache_plan is None or wave.cache is None:
        raise ValueError("wave has no planned cache actions")
    if _bind_cache(wave, result).cache_plan != result.cache_plan:
        raise ValueError("stale cache sidecar")
    return result.cache_plan


def plan(wave, budget=jr.Budget(), *, refine=True, exchange=None, ring_issue="auto"):
    # Restrict the search only for matched experiments. The usual optimizer
    # still compares serial, eligible lookahead and readiness subsets.
    if ring_issue not in ("auto", "serial", "lookahead"):
        raise ValueError("unknown rolling PI experiment")
    if ring_issue != "auto" and (
            exchange is not None or wave.pages is not None or not wave.ring or
            not wave.ring.split_pi or not wave.ring.independent or not wave.eligible or
            len(wave.grants["rdram"].windows) != 2 or refine):
        raise ValueError("matched rolling PI requires two independent landings and fixed issue order")
    if exchange is not None:
        from .joint_exchange import price_exchange
        return price_exchange(wave, exchange, budget, refine)
    if (not wave.requests or len(wave.requests)>65535 or
            len({r.band.id for r in wave.requests}) != len(wave.requests) or
            any(r.space != "cart" or not r.ready_event or not r.lease for r in wave.carry)
            or wave.policy.mode not in ("online","fixed") or
            any(space != "cart" for space in wave.policy.retain_spaces) or
            any(space != "cart" for space,_ in wave.policy.keep)):
        raise ValueError("requires unique requests, cart retention and acknowledged carry")
    if wave.pages is not None:
        joint_pages.validate(wave)
    if wave.ring:
        joint_ring.validate(wave)
    model = wave.model
    catalog, incoming, fixed = jr._input(model.graph, model.event_prices, wave.requests,
        wave.grants, wave.entry, wave.boundary, set(wave.known), wave.carry, wave.policy, budget)
    ids = {r.id for r in wave.requests}
    if (not wave.eligible <= ids or set(wave.setup)!=(set() if wave.assembly else ids) or
            any(q.unit!="cp0_tick" or q.value<=0 for q in wave.setup.values()) or
            any(g.guard_before or g.guard_after or len(g.windows)>255 for g in wave.grants.values())):
        raise ValueError("supply payload-only slot windows and positive launch costs")
    if wave.assembly:
        joint_assembly.validate(wave)
    else:
        consumers = [use for r in wave.requests for use in r.consumers]
        if (not set(model.event_prices)<=set(consumers) or
                any(model.event_prices[k].value<=0 for k in consumers) or
                set(e.id for e in model.graph.events) !=
                {wave.entry,wave.boundary,*wave.known,*consumers}):
            raise ValueError("admit a single ordered batch including final consumer costs")
        # Action v1 represents one ordered chain with no intervening unmodeled
        # work. A launch that would need a later consumer is outside this wave.
        events = {e.id:e for e in model.graph.events}
        if (len(consumers)!=len(set(consumers)) or
                any(r.known_after not in wave.known for r in wave.requests) or
                any(events[k].prerequisites != (last,) for last,k in zip(consumers,consumers[1:])) or
                not set(events[consumers[0]].prerequisites) <= {wave.entry,*wave.known}):
            raise ValueError("requires an admitted ordered consumer chain")
    protected = {("cart",r.band.id) for r in wave.requests} & incoming.keys()
    choices = jr._goals(wave.policy,catalog,incoming,wave.requests)
    masks = [frozenset(next(choices))]
    if wave.policy.mode == "online":
        masks.extend(hz._neighborhood(wave.policy,catalog,incoming,wave.requests,budget))
        masks.append(frozenset())
    observed = dict(wave.policy.observed)
    best = incumbent = None
    audit = []
    cache_rejections = []

    def admitted(spec, result):
        try:
            return _bind_cache(spec, result)
        except joint_cache.Conflict as error:
            cache_rejections.append(str(error))
            return None

    for mask in dict.fromkeys(masks):
        if not protected <= mask:
            continue
        # The matched page incumbent already overlaps SD with compute.
        options = ((False, False), (True, False))
        if wave.ring and not wave.eligible:
            options = ((False, False),)
        if wave.pages is not None:
            options = ((True,False),(True,True)) if wave.pages.detached else ((True,False),)
        if ring_issue != "auto":
            options = ((ring_issue == "lookahead", False),)
        for early,advance in options:
            p = candidate(wave,mask,incoming,fixed,early,advance=advance)
            if p is None:
                break
            p = admitted(wave, p)
            if p is None:
                continue
            if incumbent is None:
                incumbent = p
            score = (p.result.makespan, p.traffic.sd_bytes,
                     -sum(observed.get(b,0) for _,b in mask), -len(mask))
            audit.append((p.result.status,score))
            if best is None or score < best[0]:
                best = score,p
        if ring_issue == "auto" and wave.ring and wave.ring.split_pi and incumbent is not None:
            for label,variant in joint_ring.alternatives(wave,incumbent):
                trial=admitted(wave,candidate(variant,mask,incoming,fixed,bool(variant.eligible)))
                if trial is None:
                    continue
                emit(wave,trial)
                score=(trial.result.makespan,*best[0][1:])
                audit.append(("PI_"+label,score))
                if score<best[0] or (label=="ONE" and score==best[0]):
                    best=score,trial
    if best is None:
        reason = f": {cache_rejections[0]}" if cache_rejections else ""
        raise jr.SearchIncomplete("no verified serial incumbent in neighborhood" + reason)
    selected = best[1]
    landing_status = "SKIPPED"
    if (wave.policy.mode == "fixed" and len(protected) == len(wave.requests)
            and wave.eligible and len(wave.grants["rdram"].windows) > 1):
        landing_status, decisions = _resident_choices(wave, budget.seconds_per_candidate)
        if decisions is not None:
            trial = admitted(wave, candidate(wave,masks[0],incoming,fixed,True,choices=decisions))
            if trial is not None:
                score = (trial.result.makespan, *best[0][1:])
                audit.append((trial.result.status,score))
                if score <= best[0]:
                    selected = trial
    selection = selected.result.status
    status = "SKIPPED"
    if refine:
        solved = hz._solve(selected.graph, {}, event_prices=selected.event_prices,
                           time_limit_seconds=budget.seconds_per_candidate,
                           warm_start_witness=selected.witness)
        status = solved.status
        if solved.witness and solved.makespan < selected.result.makespan:
            trial = replace(selected, result=replace(solved,placement=selected.result.placement))
            try:
                hz.verify_plan(trial,wave.grants,carry=wave.carry)
                if wave.assembly or wave.ring:
                    emit(wave,trial)
            except ValueError:
                status = "REJECTED_REUSE"
            else:
                trial = admitted(wave, trial)
                if trial is not None:
                    selected = trial
                else:
                    status = "REJECTED_CACHE_OWNERSHIP"
    selected = replace(selected,candidates_tried=len(audit),
                       candidates_unknown=(status,landing_status).count("UNKNOWN"))
    if wave.pages is not None:
        joint_pages.verify(wave,selected)
    if wave.assembly or wave.ring:
        emit(wave,selected)
    details = dict(attempts=audit, solver=status, landing_solver=landing_status,
                   selection=selection)
    if wave.cache is not None:
        details["cache_rejections"] = tuple(cache_rejections)
    return selected, incumbent, details


def matched_serial(wave, selected, budget=jr.Budget(), *, primary_only=False):
    """Forbid overlap with the matched destinations or only the primary landing."""
    emit(wave,selected)
    if wave.policy.mode!="fixed" or any(t.mode=="fill" for t in selected.transfers):
        raise ValueError("requires a fixed resident stream")
    model = wave.model
    catalog,incoming,fixed = jr._input(model.graph,model.event_prices,wave.requests,
        wave.grants,wave.entry,wave.boundary,set(wave.known),wave.carry,wave.policy,budget)
    keep = frozenset(next(jr._goals(wave.policy,catalog,incoming,wave.requests)))
    placed = {r.id:r.address for r in selected.reservations}
    primary = wave.grants["rdram"].windows[0][0]
    choices = {t.id: (primary if primary_only else placed[t.ram], False)
               for t in selected.transfers}
    control = replace(wave,eligible=frozenset())
    result = candidate(control,keep,incoming,fixed,False,choices=choices)
    if result is None:
        raise jr.SearchIncomplete("no matched serial landing")
    emit(control,result)
    return _bind_cache(control, result)


def retained_assembly(wave):
    """Build a drained catalog fill or a checked RAM hit for one complete load."""
    if not wave.assembly or not wave.assembly.retained:
        raise ValueError("expected retained assembly")
    joint_assembly.validate(wave)
    model = wave.model
    catalog, incoming, fixed = jr._input(
        model.graph, model.event_prices, wave.requests, wave.grants, wave.entry,
        wave.boundary, frozenset(wave.known), wave.carry, wave.policy, jr.Budget())
    keep = next(jr._goals(wave.policy, catalog, incoming, wave.requests))
    result = candidate(wave, keep, incoming, fixed, False)
    if result is None:
        raise ValueError("retained assembly cannot bind its exact placement")
    return result, emit(wave, result)


def emit(wave, plan):
    hz.verify_plan(plan,wave.grants,carry=wave.carry)
    if plan.decision != wave.model.identity or len(plan.transfers)!=len(wave.requests):
        raise ValueError("stale wave")
    if not wave.assembly and any(isinstance(t.band,jr.CatalogSpan) for t in plan.transfers):
        raise ValueError("catalog fragments need assembly bindings")
    placed = {r.id:r for r in plan.reservations}
    rows = []
    for i,t in enumerate(plan.transfers):
        if t.band != wave.requests[i].band or t.id != wave.requests[i].id:
            raise ValueError("stale transfer")
        if t.consumers != wave.requests[i].consumers:
            raise ValueError("changed fanout")
        ram = placed[t.ram]
        cart = placed[t.cart] if t.cart is not None else None
        if cart is None:
            if (not wave.assembly or not wave.assembly.retained or not ram.incoming
                    or len(t.consumers) != 1):
                raise ValueError("RAM hit needs an acknowledged retained assembly")
            # The v1 cursor checks both indices on every action. For a RAM
            # hit this is only a logical tag, never a cartridge operation.
            c = i
        else:
            c = slot(wave.grants["cart"],cart.address,cart.size)
        d = slot(wave.grants["rdram"],ram.address,ram.size)

        if wave.assembly:
            # Fragment subleases may share a bank. Cursor slots are logical,
            # resolved to the exact verified ranges by the emitted descriptor.
            d = i

        def action(name, event, priority):
            rows.append((plan.witness[event].start, priority, i, name, c, d))

        if t.mode == "fill":
            action("SD_ISSUE",t.id+".post",3)
            action("SD_READY",t.events["sd_ready"],1)
        if cart is not None:
            action("PI_ISSUE",t.events["pi_issue"] if t.mode=="fill" or wave.assembly else t.id+".post",3)
            action("PI_JOIN_RESTORE",t.events["pi_join"],2)
        action("USE",t.consumers[0],4)
        action("RELEASE",t.events["ram_release"],0)
        if cart is not None and cart.retained and not cart.incoming:
            action("KEEP",plan.decision+".commit",5)
    for r in placed.values():
        if r.space == "cart" and r.incoming and not r.retained:
            c = slot(wave.grants["cart"],r.address,r.size)
            target = next((i for i,t in enumerate(plan.transfers)
                           if t.mode=="fill" and placed[t.cart].address==r.address),0)
            rows.append((plan.witness[r.release].start,0,target,"EVICT",c,0))
    ordered = [(i,op,c,d) for _,_,i,op,c,d in sorted(rows)]
    if [i for i,op,_,_ in ordered if op=="USE"] != list(range(len(plan.transfers))):
        raise ValueError("consumer order changed")
    if wave.pages is not None:
        joint_pages.verify(wave,plan)
    elif any(e.operation=="sd.startup" for e in plan.graph.events):
        raise ValueError("missing page capability binding")
    if wave.assembly:
        joint_assembly.verify(wave,plan,ordered)
    if wave.ring:
        joint_ring.verify(wave,plan,ordered)
    elif any(e.operation=="list.control" for e in plan.graph.events):
        raise ValueError("missing LIST capability binding")
    return ordered


def array(name, rows):
    lines = ["static const struct jg_action "+name+"[] = {"]
    lines.extend(f"    {{{i}, JG_{op}, {cart}, {ram}, 0}}," for i,op,cart,ram in rows)
    return "\n".join([*lines, "};", ""])


# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
