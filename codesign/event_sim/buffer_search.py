"""Choose timed data movement and placement together from legal schedule menus.

A lease covers [begin, end) in *events*, not guessed duration. A producer may
only reuse a slot after all of its readers have released it. A pool's unit
is an independent atom (e.g. an addressable 128 KiB page). Consumers needing
contiguous memory must use whole contiguous atoms. Timing comes from the
caller, e.g. an exact per-block Tick replay. A transition may only compose
with a matching entry state. Include live non-memory state there.

This is an exact minimum of additive costs for the supplied finite menus
unless width is set. It is not a proof about unenumerated software schedules.
"""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf


@dataclass(frozen=True, slots=True)
class Lease:
    pool: str
    begin: int
    end: int
    units: int = 1


@dataclass(frozen=True, slots=True)
class Option:
    name: str
    cost: int
    leases: tuple = ()
    uses: tuple = ()
    enter: object = None
    leave: object = None


@dataclass(frozen=True, slots=True)
class Result:
    cost: int
    choices: tuple
    features: tuple
    lower_bound: int
    transitions: int
    retained: tuple


def _requirements(options, pools):
    times = defaultdict(set)
    for o in options:
        if o.cost < 0:
            raise ValueError("costs must be nonnegative")
        for s in o.leases:
            if s.pool not in pools or s.begin >= s.end or s.units <= 0:
                raise ValueError(f"invalid lease {s}")
            times[s.pool].update((s.begin, s.end))
    keys = [(p, t) for p in sorted(times) for t in sorted(times[p])[:-1]]
    def vector(o):
        return tuple(sum(s.units for s in o.leases if s.pool == p and s.begin <= t < s.end)
                     for p, t in keys)
    return tuple(pools[p] for p, _ in keys), {o: vector(o) for o in options}


def _suffix_classes(bands, features, needs, n):
    """Equal future demand means only the tightest residual budget matters.

    Refine the partition backwards. At each cut an old class is either
    dropped (no future demand) or absorbed into one class of the next cut.
    This also handles a static object selected late but live from time zero.
    """
    ids = [-1]*n
    live = set()
    cuts = []
    for band in reversed(bands):
        new = {k for o in band for k in o.uses} - live
        req = [needs[o] for o in band] + [needs[features[k]] for k in sorted(new)]
        live |= new
        groups = {}
        keep = []
        for j in range(n):
            key = ids[j], tuple(r[j] for r in req)
            if ids[j] == -1 and not any(key[1]):
                continue
            if key not in groups:
                groups[key] = len(groups)
                keep.append((j, ids[j]))
            ids[j] = groups[key]
        cuts.append((tuple(keep), frozenset(live)))
    initial = [[] for _ in cuts[-1][0]]
    for j, k in enumerate(ids):
        if k >= 0:
            initial[k].append(j)
    cuts.reverse()
    return initial, cuts + [((), frozenset())]


def optimize(bands, pools, features=(), *, width=0, start=None, finish=None):
    """Joint schedule and storage search. Pay a shared feature only once.

    Bands are decision groups, not necessarily sequential compute intervals.
    Each option encapsulates a legal ordering, its exact leases and its exit
    signature. Equal costs break ties in input order. Width zero is exhaustive.
    """
    bands = [tuple(b) for b in bands]
    if not bands or any(not b for b in bands) or width < 0 or any(v < 0 for v in pools.values()):
        raise ValueError("missing alternatives or negative capacity")
    shared = {o.name:o for o in features}
    if (len(shared) != len(features) or any(o.uses or o.enter is not None or o.leave is not None
                                            for o in features)
            or any(not set(o.uses) <= shared.keys() for band in bands for o in band)):
        raise ValueError("invalid shared feature")
    capacity, needs = _requirements([o for b in bands for o in b]+list(features), pools)
    initial, cuts = _suffix_classes(bands, shared, needs, len(capacity))
    avail = tuple(min(capacity[i] for i in group) for group in initial)
    states = {(start, frozenset(), avail):(0, ())}
    rest = sum(min(o.cost for o in band) for band in bands)
    lower, trials, retained = inf, 0, []
    for index, band in enumerate(bands):
        rest -= min(o.cost for o in band)
        keep = cuts[index][0]
        next_groups, next_live = cuts[index+1]
        combine = [[] for _ in next_groups]
        for i, (_, target) in enumerate(keep):
            if target >= 0:
                combine[target].append(i)
        choices = defaultdict(dict)
        for o in band:
            # Two options with identical occupancy and boundary conditions
            # have the same possible continuations for this linear objective.
            uses = frozenset(o.uses)
            key = o.leave, uses, tuple(needs[o][j] for j,_ in keep)
            group = choices[o.enter]
            if key not in group or o.cost < group[key].cost:
                group[key] = o
        cache = {}
        frontier = {}
        for (mode, paid, remaining), (cost, path) in states.items():
            if (mode, paid) not in cache:
                optimized = {}
                for (leave, uses, req), o in choices[mode].items():
                    fresh = [shared[k] for k in uses - paid]
                    step = o.cost + sum(f.cost for f in fresh)
                    if fresh:
                        req = tuple(v + sum(needs[f][j] for f in fresh)
                                    for v,(j,_) in zip(req,keep))
                    key = leave, (paid | uses) & next_live, req
                    if key not in optimized or step < optimized[key][0]:
                        optimized[key] = step, o
                cache[mode,paid] = list(optimized.items())
            for (leave, carry, req), (step, choice) in cache[mode,paid]:
                trials += 1
                room = tuple(x-y for x,y in zip(remaining,req))
                if room and min(room) < 0:
                    continue
                free = tuple(min(room[i] for i in group) for group in combine)
                key = leave, carry, free
                value = cost + step
                if key not in frontier or value < frontier[key][0]:
                    frontier[key] = value, path+(choice,)
        if width and len(frontier) > width:
            ranked = sorted(frontier.items(), key=lambda item:item[1][0])
            lower = min(lower, ranked[width][1][0] + rest)
            frontier = dict(ranked[:width])
        retained.append(len(frontier))
        states = frontier
    target = finish, frozenset(), ()
    if target not in states:
        raise ValueError("no feasible plan in retained states")
    cost, path = states[target]
    return Result(cost, path, tuple(sorted({k for o in path for k in o.uses})),
                  min(cost, lower), trials, tuple(retained))


def place(result, addresses, features=(), *, address_spaces=None, atom_bytes=None):
    """Color equal-sized independent atoms using actual addresses, per pool.

    Events at the same boundary release before the next lease. The solver
    may add a lease to represent a guard or a port-specific scratch buffer.
    Addresses are integer byte offsets. Defaults put every pool into one
    address space, with one byte per unit. Supply address_spaces by pool
    for independent buses, and atom_bytes by pool to check full extents.
    """
    shared = {f.name:f for f in features}
    options = list(result.choices) + [shared[k] for k in result.features]
    live = defaultdict(list)
    available = {}
    layout = defaultdict(list)
    for pool, cells in addresses.items():
        available[pool] = sorted(cells)
        space = (address_spaces or {}).get(pool)
        unit = (atom_bytes or {}).get(pool, 1)
        if type(unit) is not int or unit < 1:
            raise ValueError(f"invalid {pool} atom size")
        for a in available[pool]:
            if type(a) is not int or a < 0:
                raise ValueError(f"invalid {pool} address")
            layout[space].append((a, a+unit, pool))
    for ranges in layout.values():
        ranges.sort()
        for a,b in zip(ranges, ranges[1:]):
            if b[0] < a[1]:
                raise ValueError(f"overlapping addresses in {a[2]} and {b[2]}")
    leases = sorted(((s.begin, i, j, s) for i,o in enumerate(options) for j,s in enumerate(o.leases)),
                    key=lambda row:row[:3])
    answer = {}
    for begin, i, j, s in leases:
        active = live[s.pool]
        free = available[s.pool]
        while active and active[0][0] <= begin:
            heappush(free, heappop(active)[1])
        if len(free) < s.units:
            raise ValueError(f"{s.pool} address pool exhausted")
        slots = tuple(heappop(free) for _ in range(s.units))
        for slot in slots:
            heappush(active, (s.end, slot))
        answer[i,j] = slots
    return answer


def optimize_windows(bands, pool, capacity, features=(), *, peak_limit=None):
    """Exact fast path for permanent data plus reusable, disjoint windows.

    Label each band i by [i, i+1). Permanent objects live on [-1, len(bands)).
    All leases use the same pool. Shared setup charges are nonnegative and
    resource-free. Use optimize() for overlapping lives or stateful edges.

    Enumerate the peak reservation and allowed features. For a fixed pair
    only the cheapest choice at each static size can matter. A knapsack
    frontier then minimizes summed cost. A solution using fewer features
    or a smaller peak is also covered in its own subproblem.
    """
    bands = [tuple(b) for b in bands]
    if not bands or any(not band for band in bands) or capacity < 0:
        raise ValueError("empty menus or negative capacity")
    setup = {f.name: f.cost for f in features}
    if (len(setup) != len(features) or any(f.uses or f.leases or f.cost < 0 or
            f.enter is not None or f.leave is not None for f in features)):
        raise ValueError("shared charges must be independent and resource-free")
    bits = {name: 1 << i for i, name in enumerate(setup)}
    menus, peaks, active = [], set(), 0
    for i, band in enumerate(bands):
        menu = {}
        for o in band:
            if (o.cost < 0 or o.enter is not None or o.leave is not None or
                    set(o.uses) - setup.keys()):
                raise ValueError("expected independent windows")
            size = scratch = 0
            for s in o.leases:
                if s.pool != pool or s.units < 1:
                    raise ValueError("wrong pool or lease size")
                if (s.begin, s.end) == (-1, len(bands)):
                    size += s.units
                elif (s.begin, s.end) == (i, i+1):
                    scratch += s.units
                else:
                    raise ValueError("nonlocal lifetime, use optimize")
            if size+scratch > capacity or peak_limit is not None and scratch > peak_limit:
                continue
            mask = sum(bits[k] for k in set(o.uses))
            active |= mask
            peaks.add(scratch)
            key = scratch, size, mask
            if key not in menu or o.cost < menu[key].cost:
                menu[key] = o
        menus.append(menu)
    charges = []
    subset = active
    while True:
        charges.append((sum(setup[k] for k in bits if subset & bits[k]), subset))
        if subset == 0:
            break
        subset = (subset-1) & active
    charges.sort()
    best, trials, winning, record = inf, 0, None, ()

    def solve(rows, limit, cutoff):
        nonlocal trials
        # Each entry is a nondominated (bytes, cost, chosen options) triple.
        dp = [(0, 0, ())]
        sizes = []
        floors = sum(min(o.cost for o in row.values()) for row in rows)
        if floors >= cutoff:
            return None
        for row in rows:
            floor = inf
            ordered = []
            for size in sorted(row):
                if row[size].cost < floor:
                    ordered.append((size, row[size]))
                    floor = row[size].cost
            floors -= floor
            upper = cutoff-floors
            dist, parents = [upper]*(limit+1), [None]*(limit+1)
            for used, cost, path in dp:
                for size, o in ordered:
                    target = used+size
                    if target > limit:
                        break
                    trials += 1
                    val = cost+o.cost
                    if val < dist[target]:
                        dist[target] = val
                        parents[target] = (path, o)
            dp = []
            for used, value in enumerate(dist):
                if value < upper:
                    path, o = parents[used]
                    dp.append((used, value, path+(o,)))
                    upper = value
            if not dp:
                return None
            sizes.append(len(dp))
        return dp[-1][1], dp[-1][2], tuple(sizes)

    # Examine more aggressive prefetch first to find a useful incumbent.
    # A relaxed solution also gives a lower bound for every allowed subset.
    for peak in sorted(peaks, reverse=True):
        limit = capacity-peak
        grouped = []
        for menu in menus:
            by_size = {}
            for (n, size, mask), o in menu.items():
                if n <= peak and size <= limit:
                    group = by_size.setdefault(size, {})
                    if mask not in group or o.cost < group[mask].cost:
                        group[mask] = o
            grouped.append({size: sorted(g.items(), key=lambda x:x[1].cost)
                            for size,g in by_size.items()})
        if not all(grouped):
            continue
        relaxed = solve([{k:g[0][1] for k,g in choices.items()} for choices in grouped],
                        limit, best)
        if relaxed is None:
            continue

        def consider(found):
            nonlocal best, winning, record
            value, path, sizes = found
            paid = {k for o in path for k in o.uses}
            actual = value + sum(setup[k] for k in paid)
            if actual < best:
                best, winning, record = actual, path, sizes

        consider(relaxed)
        for charge, mask in charges:
            if relaxed[0]+charge >= best:
                break
            if mask == active:
                continue
            rows = []
            for choices in grouped:
                row = {}
                for size, g in choices.items():
                    for needed,o in g:
                        if not needed & ~mask:
                            row[size] = o
                            break
                rows.append(row)
            if all(rows):
                outcome = solve(rows, limit, best-charge)
                if outcome is not None:
                    consider(outcome)
    if winning is None:
        raise ValueError("no feasible plan")
    used = tuple(sorted({k for o in winning for k in o.uses}))
    return Result(best, winning, used, best, trials, record)
