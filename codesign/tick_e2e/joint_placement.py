"""Bounded selection of ordered retention prefixes and guarded persistent slots."""
from dataclasses import dataclass
from time import monotonic
from ortools.sat.python import cp_model
from codesign.tick_e2e import window_pack
from codesign.tick_e2e.placement import Buffer, verify_joint_placement
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e.replay import replay


@dataclass(frozen=True)
class Pool:
    name: str
    size: int
    alignment: int
    before: int
    after: int
    # Marginal expected saved ticks by rank, inclusive of fill opportunity cost.
    values: tuple
    minimum: int = 0

    def spec(self):
        return self.size, self.alignment, self.before, self.after


def objects(pools, counts):
    if len(pools)!=len(counts) or len(set(p.name for p in pools))!=len(pools):
        raise ValueError("invalid pool identities")
    result = []
    for p,n in zip(pools,counts):
        if type(n)!=int or not 0<=p.minimum<=n<=len(p.values):
            raise ValueError("quota outside admission")
        for rank in range(n):
            result.append(dict(id=f"{p.name}s{rank}",size=p.size,alignment=p.alignment,
                               guard_before=p.before,guard_after=p.after))
    return result


def verify(pools, counts, windows, exclusions, assignment):
    specs = objects(pools,counts)
    window_pack.validate(specs,windows,exclusions,assignment)
    return sum(sum(p.values[:n]) for p,n in zip(pools,counts))


def _cell_counts(model, gaps, counts, limit, align, before, after):
    """Assign fixed or solver-selected multiplicities to disjoint spans."""
    extra = ((before+after+align-1)//align)*align
    cells = {}
    for size, count in counts.items():
        if size <= 0 or size % align:
            raise ValueError("payload not aligned")
        for j in range(len(gaps)):
            cells[size,j] = model.new_int_var(0,limit,f"s{size}g{j}")
        model.add(sum(cells[size,j] for j in range(len(gaps))) == count)
    total_capacity = 0
    for j,(lo,hi,_) in enumerate(gaps):
        first = ((lo+before+align-1)//align)*align
        capacity = max(0,hi-first+extra-after)
        model.add(sum((size+extra)*cells[size,j] for size in counts)<=capacity)
        total_capacity += capacity
    # Expose the aggregate knapsack directly to the retention variables,
    # before search starts branching on gap assignments.
    model.add(sum((size+extra)*count for size,count in counts.items()) <= total_capacity)
    return cells


def aligned_pack(specs, windows, exclusions, states):
    """Bounded count formulation when alignment and exterior guards agree.

    In each gap the first payload is aligned. Each following step is the
    preceding payload plus both guards rounded up. For payloads divisible
    by alignment, the unused tail correction is independent of order.
    """
    shapes, ranges, excluded = window_pack._inputs(specs, windows, exclusions)
    geometry = {(a,b,c) for _,a,b,c,_ in shapes.values()}
    if len(geometry)!=1:
        raise window_pack.SearchLimit("heterogeneous strides")
    (align,before,after), = geometry
    if any(size%align for size,*_ in shapes.values()):
        raise window_pack.SearchLimit("unaligned payload")
    gaps = list(window_pack._gaps(ranges,excluded))
    sizes = sorted({s[0] for s in shapes.values()})
    if len(gaps)*len(sizes)>states:
        raise window_pack.SearchLimit("shape matrix")
    model = cp_model.CpModel()
    counts = {size: sum(s[0]==size for s in shapes.values()) for size in sizes}
    cells = _cell_counts(model, gaps, counts, len(specs), align, before, after)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 0.025
    status = solver.solve(model)
    if status==cp_model.INFEASIBLE:
        raise window_pack.NoPlacement("aligned counts cannot fit")
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):
        raise window_pack.SearchLimit(solver.status_name(status))
    available = {size:[x for x in specs if x["size"]==size] for size in sizes}
    assignment = {}
    for j,(lo,hi,_) in enumerate(gaps):
        local = [available[size].pop() for size in sizes for _ in range(solver.value(cells[size,j]))]
        if local:
            assignment.update(window_pack.pack(local,[dict(id="gap",start=lo,end=hi)],(),
                                               max_states=states))
    return assignment


def solve(pools, control, windows, exclusions, *, candidates=16, states=1500, frontier=4096,
          fixed_mix=False, propose_gap=None):
    """Compress identical physical shapes. A timeout always keeps the verified seed."""
    start = monotonic()
    counts, address = control
    baseline = verify(pools,counts,windows,exclusions,address)
    best = (baseline,tuple(counts),address)
    shapes = list(dict.fromkeys(p.spec() for p in pools))
    # Count only available bytes. With a large pinned object inside a pool,
    # counting its bytes can exhaust the entire candidate budget on impossible
    # shapes before trying even one feasible placement.
    _, ranges, reserved = window_pack._inputs([], windows, exclusions)
    total = sum(hi - lo for lo, hi, _ in window_pack._gaps(ranges, reserved))
    if min(candidates,states,frontier)<1:
        raise ValueError("nonpositive search budget")
    # Keep the highest benefit prefix combination per shape-count vector.
    # Membership does not affect packing. Break ties toward the incumbent.
    dp = {(0,)*len(shapes):(0,0,())}
    truncated = False
    for p,old in zip(pools,counts):
        j = shapes.index(p.spec())
        nxt = {}
        for key,(value,stability,prefix) in dp.items():
            for n in range(p.minimum,len(p.values)+1):
                k = key[:j]+(key[j]+n,)+key[j+1:]
                if sum(q*(size+b+a) for q,(size,_,b,a) in zip(k,shapes))>total:
                    continue
                trial = (value+sum(p.values[:n]),stability-abs(n-old),prefix+(n,))
                if k not in nxt or trial>nxt[k]:
                    nxt[k] = trial
        if len(nxt)>frontier:
            truncated = True
            nxt = dict(sorted(nxt.items(),key=lambda item:item[1],reverse=True)[:frontier])
        dp = nxt
    if fixed_mix:
        key = tuple(sum(n for p,n in zip(pools,counts) if p.spec()==shape) for shape in shapes)
        dp = {key:dp[key]} if key in dp else {}
    attempts = unknown = 0
    selected_specs = ()
    upper = best[0]
    for value,_,quota in sorted(dp.values(),reverse=True):
        if value<=best[0]:
            break
        if attempts>=candidates:
            upper = max(upper,value)
            truncated = True
            break
        attempts += 1
        try:
            specs = objects(pools,quota)
            try:
                assignment = window_pack.pack(specs,windows,exclusions,max_states=states)
            except window_pack.SearchLimit:
                assignment = aligned_pack(specs,windows,exclusions,states)
        except window_pack.SearchLimit:
            unknown += 1
            upper = max(upper,value)
            continue
        except window_pack.NoPlacement:
            continue
        score = verify(pools,quota,windows,exclusions,assignment)
        best = (score,quota,assignment)
        selected_specs = specs
        break
    audit = dict(incumbent=baseline,selected=best[0],packing_attempts=attempts,
                 unknown=unknown,truncated=truncated,elapsed_ms=round(1000*(monotonic()-start),3),
                 status="bounded" if truncated or unknown else "optimal_prefix_model",
                 upper=None if truncated else max(upper,best[0]))
    if propose_gap is not None:
        assignment = dict(best[2])
        calls = accepted = 0
        for lo, hi, _ in window_pack._gaps(ranges, reserved):
            local = [obj for obj in selected_specs if lo <= assignment[obj["id"]] < hi]
            if not local:
                continue
            calls += 1
            proposed = propose_gap(local, lo, hi)
            if proposed is None:
                continue
            try:
                window_pack.validate(local, [dict(id="gap", start=lo, end=hi)], (), proposed)
            except ValueError:
                continue
            accepted += 1
            assignment.update(proposed)
        verify(pools, best[1], windows, exclusions, assignment)
        best = (best[0], best[1], assignment)
        audit.update(proposal_calls=calls, selected_proposals=accepted)
    return best[1],best[2],audit


def verify_lifetimes(model, specs, assignment, holds):
    """Check guarded byte lifetimes on the caller's Tick wave graph."""
    witness = {s.event_id:Interval(s.start,s.end)
               for s in replay(model.graph,{},event_prices=model.event_prices)}
    buffers = []
    for x in specs:
        name = x["id"]
        start = assignment[name]-x["guard_before"]
        buffers.append(Buffer(name,x["size"]+x["guard_before"]+x["guard_after"],1,
                              *holds[name],fixed_address=start))
    return verify_joint_placement(model.graph,{},witness,buffers,
                                  max((b.fixed_address+b.size for b in buffers),default=1),
                                  {b.name:b.fixed_address for b in buffers},
                                  event_prices=model.event_prices)


def bind_prefix(pools, counts, assignment, admitted):
    """Bind ranked, admitted sequences of contiguous bands to guarded owners.

    Return fixed Tick policy plus ordered cart payload grants. Outer guards
    remain the responsibility of the verified owner until final handback.
    """
    from codesign.tick_e2e.joint_residency import Policy
    pins, groups, payloads = [], [], []
    for spec in objects(pools,counts):
        name = spec["id"]
        bands = admitted[name]
        start = address = assignment[name]
        for band in bands:
            pins.append(("cart",band.id,address))
            payloads.append((address,address+band.sd_bytes))
            address += band.sd_bytes
        if address-start != spec["size"]:
            raise ValueError("band group does not fill its guarded owner")
        groups.append(tuple(b.id for b in bands))
    if len({b for _,b,_ in pins})!=len(pins):
        raise ValueError("ambiguous admitted identity")
    return Policy(mode="fixed",keep=tuple((s,b) for s,b,_ in pins),groups=tuple(groups),
                  fixed_addresses=tuple(pins)),tuple(payloads)


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
