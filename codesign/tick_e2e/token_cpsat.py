"""One CP-SAT model for a token with conditional issue edges and physical homes.

The admitted graph supplies the controller's resource order. Each switch
changes precedence, never the amount of traffic. Equal keys tie repeated
admissions to a single guest template. Layouts relocate whole disjoint
windows as a unit, preserving internal aliases and all final-use edges.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from math import ceil, isfinite
from ortools.sat.python import cp_model

from .joint_residency import FixedReservation
from .verify_schedule import Interval, verify_schedule


def retained_prefixes(classes, incumbent, avoided):
    """Allocate existing compatible slots to ranked prefixes before scheduling.

    avoided[i][r] is the predicted SD byte saving for retaining rank r in
    layer i, in a common integer scale. Do not mix in retrospective hits.
    """
    rows = list(zip(classes, incumbent, avoided, strict=True))
    model = cp_model.CpModel()
    pools = defaultdict(list)
    gains, changes, counts = [], [], []
    for layer, (shape, old, values) in enumerate(rows):
        if (type(old) is not int or not 0 <= old <= len(values)
                or any(type(v) is not int or v < 0 for v in values)):
            raise ValueError("invalid retained prefix costs")
        choose = [model.new_bool_var(f"keep_{layer}_{r}") for r in range(len(values))]
        for a, b in zip(choose, choose[1:]):
            model.add(a >= b)
        counts.append(sum(choose))
        pools[shape].append(layer)
        gains.extend(v * bit for v, bit in zip(values, choose))
        changes.extend(choose[old:])
    for layers in pools.values():
        model.add(sum(counts[i] for i in layers) == sum(incumbent[i] for i in layers))
    # Moving every slot is less valuable than one unit of the primary objective.
    model.maximize(sum(gains) * (sum(incumbent) + 1) - sum(changes))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        raise RuntimeError(f"retention solve: {solver.status_name(status)}")
    return [solver.value(count) for count in counts]


@dataclass(frozen=True)
class Switch:
    key: tuple
    serial: tuple  # pairs of (source, destination)
    early: tuple
    initial: bool
    launch: tuple = ()  # automatic (prepared, issue) pairs, same tick
    cpu_move: tuple = ()  # post, then the contiguous retirements it may precede


def fifo_pairs(tasks, witness, switches=()):
    """Preserve order outside switchable post/retirement blocks.

    Both orders have the same neighbors. Inside the block the switch
    dependencies place the post on one side of the entire retirement chain.
    """
    order = sorted(tasks, key=lambda k: witness[k].start)
    blocks = {}
    positions = {k: i for i, k in enumerate(order)}
    occupied = set()
    for switch in switches:
        block = switch.cpu_move
        if not block:
            continue
        if len(block) < 2 or not set(block) <= positions.keys() or occupied.intersection(block):
            raise ValueError("missing or overlapping CPU handoff")
        start = min(positions[k] for k in block)
        actual = tuple(order[start:start+len(block)])
        if actual not in (block, block[1:] + block[:1]):
            raise ValueError("handoff crosses unrelated CPU work")
        occupied.update(block)
        blocks[start] = block
    i, ends = 0, ()
    while i < len(order):
        block = blocks.get(i, (order[i],))
        for src in ends:
            for dst in block[:2]:
                yield src, dst
        yield from zip(block[1:], block[2:])
        ends = (block[0],) if len(block) == 1 else (block[0], block[-1])
        i += len(block)


@dataclass(frozen=True)
class Layout:
    windows: tuple  # (space, low, high) for each physical home
    penalty: int = 0  # tie break only, never charged twice as service
    rolling: tuple = ()  # logical page ID -> source, validated by the transport


@dataclass(frozen=True)
class Solution:
    status: str
    ticks: int
    lower_bound: int
    witness: dict
    choices: dict
    layout: Layout
    addresses: dict
    baseline: int
    correction: int = 0
    score_bound: int = 0

    @property
    def gap(self):
        score = self.ticks + self.correction
        return (score-(self.score_bound or self.lower_bound))/score if score else 0


def _homes(reservations, original, layouts):
    """Check a bijection of physical landing slots, including fixed exclusions."""
    fixed, movable = set(), {}
    pinned = {(r.space, *r.range) for r in reservations if isinstance(r, FixedReservation)}
    for r in reservations:
        if isinstance(r, FixedReservation):
            continue
        a, b = r.range
        occupied = False
        for i, (space, lo, hi) in enumerate(original.windows):
            if r.space != space or b <= lo or hi <= a:
                continue
            if r.incoming or r.retained or not lo <= a < b <= hi or occupied:
                raise ValueError("cannot move a partial or retained reservation")
            movable[r.id] = (i, r.address-lo)
            occupied = True
        if not occupied:
            fixed.add((r.space,a,b))
    if original not in layouts:
        raise ValueError("missing incumbent layout")
    for option in layouts:
        if (len(option.rolling) != len(original.rolling) or
                len(set(option.rolling)) != len(option.rolling) or
                any(type(a) is not int or a < 0 for a in option.rolling)):
            raise ValueError("inconsistent rolling page domain")
        if type(option.penalty) is not int:
            raise ValueError("layout price must be integral")
        seen = set(fixed)
        for (s,a,b), (t,c,d) in zip(original.windows,option.windows,strict=True):
            if (s != t or b-a != d-c or not 0 <= c < d or
                    any(t == u and c < y and x < d for u,x,y in seen) or
                    ((a,b) != (c,d) and any(t == u and c < y and x < d for u,x,y in pinned))):
                raise ValueError("incompatible physical layout")
            seen.add((t,c,d))
    return movable


def _edges(graph, switches):
    deps = {e.id: set(e.prerequisites) for e in graph.events}
    initial = {}
    for switch in switches:
        if switch.initial != initial.setdefault(switch.key, switch.initial):
            raise ValueError("inconsistent shared template")
        for a,b in switch.early if switch.initial else switch.serial:
            if a not in deps[b]:
                raise ValueError("missing original issue edge")
            deps[b].remove(a)
    return deps, initial


def _project(graph, deps, switches, selected):
    extra = defaultdict(list)
    for switch in switches:
        for a,b in switch.early if selected[switch.key] else switch.serial:
            extra[b].append(a)
    return replace(graph,events=tuple(replace(e,prerequisites=tuple(sorted(
        deps[e.id].union(extra[e.id])))) for e in graph.events))


def solve(token, switches=(), *, layouts=(Layout(()),), original=None, seconds=15,
          fixed_order=True, residuals=None):
    """Optimize an admitted token. The bound is conditional on its cuts and domains.

    A fixed command stream permits exact unary resource chains in place of
    disjunctions. Otherwise let CP-SAT arbitrate free same-resource order.
    The supplied witness is always a feasible incumbent, including on timeout.
    Optional per-key (serial, early) residuals rank competing implementations.
    A matched difference is paid once per shared key, outside the event clock.
    """
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("invalid time limit")
    original = layouts[0] if original is None else original
    movable = _homes(token.reservations,original,layouts)
    graph = token.model.graph
    if not graph.complete or any(e.interruptible_at for e in graph.events):
        raise ValueError("requires complete non-preemptible events")
    before = token.verify(token.witness)
    duration = {k:iv.end-iv.start for k,iv in token.witness.items()}
    switches = tuple(switches)
    deps, initial = _edges(graph,switches)
    residuals = {} if residuals is None else residuals
    if any(k not in initial or len(row) != 2 or
           any(type(v) is not int or v < 0 for v in row)
           for k,row in residuals.items()):
        raise ValueError("invalid measured residual")
    def correction(choices):
        return sum(row[choices[k]] for k,row in residuals.items())
    incumbent = before + correction(initial)
    m = cp_model.CpModel()
    claims = defaultdict(list)
    for e in graph.events:
        if duration[e.id]:
            for r in e.resources:
                claims[r].append(e.id)
    if fixed_order:
        for rail, tasks in claims.items():
            for a,b in fifo_pairs(tasks, token.witness, switches if rail=="cpu" else ()):
                deps[b].add(a)
    # Forward and reverse longest paths on the unconditional DAG. Removing
    # the switch arcs is a relaxation, so these bounds also hold when they
    # are restored. Closed boundaries propagate all the way to the last user.
    order = tuple(TopologicalSorter(deps).static_order())
    lo, hi = {}, {k:incumbent-duration[k] for k in order}
    for k in order:
        lo[k] = max((lo[a]+duration[a] for a in deps[k]),default=0)
    for k in reversed(order):
        for a in deps[k]:
            hi[a] = min(hi[a],hi[k]-duration[a])
    starts, ends = {}, {}
    for k in order:
        start = starts[k] = m.new_int_var(lo[k],hi[k],"t")
        ends[k] = start+duration[k]
        m.add_hint(start,token.witness[k].start)
        for a in deps[k]:
            m.add(start >= ends[a])
    if not fixed_order:
        for tasks in claims.values():
            m.add_no_overlap([m.new_fixed_size_interval_var(starts[k],duration[k],"") for k in tasks])
    bits = {key:m.new_bool_var("issue") for key in initial}
    for key,value in initial.items():
        m.add_hint(bits[key],int(value))
    for switch in switches:
        bit = bits[switch.key]
        for literal, edges in ((bit,switch.early),(bit.Not(),switch.serial)):
            for a,b in edges:
                m.add(starts[b] >= ends[a]).only_enforce_if(literal)
        for arm,issue in switch.launch:
            m.add(starts[issue] == ends[arm])
    # Alias order for all mutable reservations is included in the input DAG.
    # The physical home selector also binds every packed PI to its real base.
    loc = m.new_int_var(0,len(layouts)-1,"layout")
    m.add_hint(loc, layouts.index(original))
    bases = []
    for i,(_,addr,_) in enumerate(original.windows):
        values = [l.windows[i][1] for l in layouts]
        base = m.new_int_var(min(values),max(values),"address")
        m.add_element(loc,values,base)
        m.add_hint(base,addr)
        bases.append(base)
    page_vars = []
    for i, addr in enumerate(original.rolling):
        values = [l.rolling[i] for l in layouts]
        base = m.new_int_var(min(values),max(values),"page_"+str(i))
        m.add_element(loc,values,base)
        m.add_hint(base,addr)
        page_vars.append(base)
    price = [x.penalty for x in layouts]
    delta = m.new_int_var(min(price),max(price),"layout-cost")
    m.add_element(loc,price,delta)
    m.add_hint(delta,original.penalty)
    floor = max((sum(duration[k] for k in tasks) for tasks in claims.values()), default=0)
    floor = max(floor,max((lo[k]+duration[k] for k in order),default=0))
    wall = m.new_int_var(floor,incumbent,"token")
    for k in set(ends).difference(a for v in deps.values() for a in v):
        m.add(wall >= ends[k])
    m.add_hint(wall,before)
    scale = 1 + max(price)-min(price)
    score = wall + sum(a + (b-a)*bits[k] for k,(a,b) in residuals.items())
    m.add(score <= incumbent)
    m.minimize(score*scale + delta-min(price))
    score_bound = floor
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.cp_model_presolve = True
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.max_presolve_iterations = 1
    solver.parameters.linearization_level = 0
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(m)
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        picked = {k:solver.boolean_value(b) for k,b in bits.items()}
        layout = layouts[solver.value(loc)]
        if tuple(solver.value(a) for a in page_vars) != layout.rolling:
            raise ValueError("inconsistent rolling addresses")
        addresses = {k:solver.value(bases[i])+off for k,(i,off) in movable.items()}
        witness = {k:Interval(solver.value(starts[k]),solver.value(ends[k])) for k in starts}
        ticks = solver.value(wall)
        # The secondary objective contributes at most scale-1 to the bound.
        score_bound = max(floor,ceil((solver.best_objective_bound-scale+1)/scale))
        if not residuals:
            floor = score_bound
    elif status == cp_model.UNKNOWN:
        layout, picked, witness, ticks = original, initial, token.witness, before
        addresses = {k:original.windows[i][1]+off for k,(i,off) in movable.items()}
    else:
        raise ValueError("whole-token incumbent excluded: "+solver.status_name(status))
    if any(witness[issue].start != witness[arm].end for switch in switches
           for arm,issue in switch.launch):
        raise ValueError("asynchronous launch after arm")
    checked = _project(graph,deps,switches,picked)
    adjustment = correction(picked)
    if (verify_schedule(checked,token.model.event_prices,witness) != ticks or
            ticks < floor or not score_bound <= ticks+adjustment <= incumbent):
        raise ValueError("whole-token replay mismatch")
    return Solution(solver.status_name(status),ticks,floor,witness,picked,layout,addresses,
                    before,adjustment,score_bound)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
