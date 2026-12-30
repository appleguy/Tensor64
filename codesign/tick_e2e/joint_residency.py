"""One observed route wave through the canonical Tick joint CP-SAT path."""

from dataclasses import asdict, dataclass, replace
from itertools import chain
from math import isfinite
from typing import Mapping

from .joint_cache import Plan as CachePlan

from codesign.tick_e2e.cpsat import ScheduleResult, solve
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.placement import Buffer, verify_joint_placement
from codesign.tick_e2e.verify_schedule import Interval

_SCHEMA = "t64.tick.joint-residency.v1"
_SPACES = ("cart", "rdram")
_AXIS = 1 << 32
_CAPACITY = 2 * _AXIS


@dataclass(frozen=True)
class Band:
    """SD-backed packet. Shared and dense tensors have no expert index."""

    id: str
    image: str
    layer: int
    expert: int | None
    role: str
    row: int
    file_offset: int
    lba: int
    sd_sectors: int
    pi_bytes: int
    valid_bytes: int
    pi_offset: int = 0

    @property
    def sd_bytes(self):
        return self.sd_sectors * 512

    def __post_init__(self):
        if (not all(isinstance(s, str) and s.strip() for s in
                    (self.id, self.image, self.role))
                or (self.expert is not None and
                    (type(self.expert) is not int or self.expert < 0))
                or any(type(n) is not int or n < 0 for n in
                       (self.layer, self.row, self.file_offset, self.lba,
                        self.sd_sectors, self.pi_bytes, self.valid_bytes, self.pi_offset))
                or self.file_offset % 512 or not 0 < self.valid_bytes <= self.pi_bytes
                or self.pi_offset + self.pi_bytes > self.sd_bytes):
            raise ValueError("invalid packed band extent")


@dataclass(frozen=True)
class CatalogSpan:
    """Exact PI-only bytes from acknowledged immutable backing. No SD extent."""
    id: str
    image: str
    role: str
    pi_bytes: int
    source: int
    pi_offset = 0
    sd_bytes = sd_sectors = 0

    @property
    def valid_bytes(self):
        return self.pi_bytes

    def __post_init__(self):
        if (type(self.pi_bytes) is not int or self.pi_bytes<=0 or
                type(self.source) is not int or not 0<=self.source<=_AXIS-self.pi_bytes or
                not all(isinstance(k,str) and k.strip() for k in (self.id,self.image,self.role))):
            raise ValueError("invalid catalog span")


@dataclass(frozen=True)
class Request:
    id: str
    band: Band | CatalogSpan
    known_after: str
    consumers: tuple[str, ...]
    sd: Quantity | None
    pi: Quantity
    join: Quantity | None = None
    after_previous_join: bool = False


@dataclass(frozen=True)
class Grant:
    """Half-open physical windows and exclusions, with byte-addressed guards."""
    windows: tuple[tuple[int, int], ...]
    exclusions: tuple[tuple[int, int], ...] = ()
    align: int = 16
    guard_before: int = 4
    guard_after: int = 4

    def __post_init__(self):
        for ranges in (self.windows, self.exclusions):
            if (any(type(a) is not int or type(b) is not int or not 0 <= a < b <= _AXIS
                    for a, b in ranges)
                    or any(b > c for (_, b), (c, _) in zip(
                        sorted(ranges), sorted(ranges)[1:]))):
                raise ValueError("invalid or overlapping grant ranges")
        if (type(self.align) is not int or self.align <= 0
                or any(type(n) is not int or n < 0
                       for n in (self.guard_before, self.guard_after))):
            raise ValueError("invalid grant alignment or guards")

    def bounds(self, address, size):
        return (address - self.guard_before, address + size + self.guard_after)

    def gaps(self):
        """Free half-open intervals. An allocation cannot span adjacent grants."""
        exclusions = sorted(self.exclusions)
        for start, end in self.windows:
            cursor = start
            for lo, hi in exclusions:
                if hi <= cursor:
                    continue
                if lo >= end:
                    break
                if cursor < lo:
                    yield cursor, lo
                cursor = max(cursor, hi)
            if cursor < end:
                yield cursor, end

    def addresses(self, size):
        """Yield legal aligned payload starts, including the last exact fit."""
        if type(size) is not int or size <= 0:
            raise ValueError("invalid payload size")
        for lo, hi in self.gaps():
            first = lo + self.guard_before
            first += (-first) % self.align
            yield from range(first, hi - self.guard_after - size + 1, self.align)

    def permits(self, address, size):
        lo, hi = self.bounds(address, size)
        return (type(address) is int and address % self.align == 0
                and any(a <= lo < hi <= b for a, b in self.windows)
                and all(hi <= a or b <= lo for a, b in self.exclusions))


@dataclass(frozen=True)
class Resident:
    """A complete, acknowledged band at the preceding decision boundary."""
    space: str
    band: Band | CatalogSpan
    address: int
    lease: str | None = None
    ready_event: str | None = None
    guarded_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class Policy:
    """Fixed set or bounded frequency policy using supplied observed counts."""
    mode: str = "online"
    keep: tuple[tuple[str, str], ...] = ()
    observed: tuple[tuple[str, int], ...] = ()
    groups: tuple[tuple[str, ...], ...] = ()
    retain_spaces: tuple[str, ...] = ("cart",)
    max_resident_units: int = 2
    fixed_addresses: tuple[tuple[str, str, int], ...] = ()


@dataclass(frozen=True)
class Budget:
    max_candidates: int = 12
    address_variants: int = 2
    seconds_per_candidate: float = 0.25


@dataclass(frozen=True)
class Reservation:
    id: str
    band: Band | CatalogSpan
    space: str
    address: int
    size: int
    range: tuple[int, int]
    guard_before: int | None
    guard_after: int | None
    acquire: str
    ready: str
    release: str
    incoming: bool
    retained: bool
    prior_lease: str | None = None
    prior_ready: str | None = None


class FixedReservation(Reservation):
    """A linked address that can alias a movable landing at different times."""


@dataclass(frozen=True)
class Transfer:
    id: str
    band: Band | CatalogSpan
    mode: str
    cart: str | None
    ram: str
    consumers: tuple[str, ...]
    events: Mapping[str, str]


@dataclass(frozen=True)
class GroupReady:
    space: str
    band_ids: tuple[str, ...]
    reservations: tuple[str, ...]
    ready: str


@dataclass(frozen=True)
class Traffic:
    sd_calls: int
    sd_sectors: int
    sd_bytes: int
    pi_calls: int
    pi_bytes: int
    valid_bytes: int
    cart_hits: int
    ram_hits: int


@dataclass(frozen=True)
class PlanResult:
    decision: str
    policy: str
    graph: Graph
    event_prices: Mapping[str, Quantity]
    bindings: Mapping[str, dict]
    result: ScheduleResult
    transfers: tuple[Transfer, ...]
    reservations: tuple[Reservation, ...]
    evictions: tuple[str, ...]
    groups: tuple[GroupReady, ...]
    next_carry: tuple[Resident, ...]
    traffic: Traffic
    candidates_tried: int
    candidates_unknown: int = 0
    cache_plan: CachePlan | None = None

    @property
    def witness(self):
        return self.result.witness

    def to_dict(self):
        return {
            **({"cache_plan": asdict(self.cache_plan)} if self.cache_plan is not None else {}),
            "schema": _SCHEMA, "decision": self.decision, "policy": self.policy,
            "evidence": "modeled", "transfers": [asdict(t) for t in self.transfers],
            "reservations": [asdict(r) for r in self.reservations],
            "evictions": self.evictions, "groups": [asdict(g) for g in self.groups],
            "next_carry": [asdict(r) for r in self.next_carry],
            "traffic": asdict(self.traffic), "event_prices": {
                k: asdict(v) for k, v in self.event_prices.items()},
            "witness": {k: asdict(v) for k, v in self.witness.items()},
            "prerequisites": {e.id: e.prerequisites for e in self.graph.events},
            "service_resources": {e.id: e.resources for e in self.graph.events if e.resources},
            "candidates_tried": self.candidates_tried,
            "candidates_unknown": self.candidates_unknown,
        }


class NoFeasiblePlan(ValueError):
    """All attempted layouts were ruled out, possibly within a bounded search."""


class SearchIncomplete(ValueError):
    """No witness found and at least one candidate has unresolved feasibility."""


def _finish_search(best, tried, unknown):
    if best is not None:
        return replace(best[1], candidates_tried=tried, candidates_unknown=unknown)
    if unknown:
        raise SearchIncomplete(f"no witness: CP-SAT returned UNKNOWN for {unknown}/{tried} "
                               "candidates within the search budget")
    raise NoFeasiblePlan(f"no feasible layout among the attempted candidates ({tried} solves)")


def _unresolved(result):
    if result.status == "UNKNOWN":
        return 1
    if result.status != "INFEASIBLE":
        raise ValueError(f"unexpected solver result without witness: {result.status}")
    return 0


@dataclass(frozen=True)
class _Allocation:
    id: str
    band: Band | CatalogSpan
    space: str
    acquire: str
    ready: str
    release: str
    retained: bool
    incoming: bool

    @property
    def size(self):
        return _band_size(self.space, self.band)


def _band_size(space, band):
    return band.sd_bytes if space == "cart" and not isinstance(band, CatalogSpan) else band.pi_bytes


def _distinct(values):
    return tuple(dict.fromkeys(values))


def _overlap(left, right):
    return left[0] < right[1] and right[0] < left[1]


def _goals(policy, catalog, incoming, requests):
    groups = [tuple(group) for group in policy.groups]
    grouped = [key for group in groups for key in group]
    counts = dict(policy.observed)
    if (policy.mode not in ("fixed", "online", "hindsight")
            or len(grouped) != len(set(grouped)) or any(not group for group in groups)
            or type(policy.max_resident_units) is not int or policy.max_resident_units < 0
            or not set(policy.retain_spaces) <= set(_SPACES)
            or len(counts) != len(policy.observed)
            or any(type(n) is not int or n < 0 for n in counts.values())):
        raise ValueError("invalid residency policy")
    requested = {r.band.id for r in requests}
    groups.extend((key,) for key in sorted(catalog.keys() - set(grouped)))
    complete = [(space, group) for space in _SPACES for group in groups
                if all(key in requested or (space, key) in incoming for key in group)]
    if policy.mode != "online":
        keep = set(policy.keep)
        allowed = {(space, key) for space, group in complete for key in group}
        if (not keep <= allowed or any(
                0 < sum((space, k) in keep for k in group) < len(group)
                for space in _SPACES for group in groups)):
            raise ValueError("fixed retention requires every band in the group")
        yield keep
        return
    ranked = sorted(((space, keys) for space, keys in complete
                     if space in policy.retain_spaces),
                    key=lambda item: (-sum(counts.get(k, 0) for k in item[1]),
                                      -sum(k in requested for k in item[1]), item))
    ranked = ranked[:policy.max_resident_units]
    # Include scratch-only even if the larger resident candidates fail.
    for count in _distinct((len(ranked), 0, *range(len(ranked) - 1, 0, -1))):
        yield {(space, key) for space, keys in ranked[:count] for key in keys}


def _positions(grant, size, blocked, limit):
    """Take both aligned ends of each permitted gap, with a bounded inner probe."""
    spans = sorted((*grant.exclusions, *blocked))
    for start, end in sorted(grant.windows):
        cursor = start
        for lo, hi in chain(spans, ((end, end),)):
            if lo >= end:
                lo, hi = end, end
            gap_end = min(lo, end)
            first = ((cursor + grant.guard_before + grant.align - 1)
                     // grant.align * grant.align)
            last = (gap_end - grant.guard_after - size) // grant.align * grant.align
            if first <= last:
                stride = ((size + grant.guard_before + grant.guard_after + grant.align - 1)
                          // grant.align * grant.align)
                yield from _distinct((*range(first, min(last + 1, first + stride * limit),
                                              stride), last))
            cursor = max(cursor, hi)
            if cursor >= end:
                break


def _assign(allocations, grants, incoming, fixed, variant, width):
    assigned, permanent, scratch = {}, {s: [] for s in _SPACES}, {s: [] for s in _SPACES}
    for a in sorted(allocations, key=lambda r: (not r.incoming, not r.retained,
                                                -r.size, r.id)):
        grant = grants[a.space]
        key = (a.space, a.band.id)
        if a.incoming:
            address = incoming[key].address
        elif a.retained and key in fixed:
            address = fixed[key]
        else:
            blocked = permanent[a.space]
            available = list(_positions(grant, a.size, blocked, width))
            if not available and not a.retained and variant:
                # A fresh retained allocation may begin after an earlier scratch use.
                available = list(_positions(grant, a.size, (), width))
            if not available:
                return None
            # Probe distinct scratch positions first, then permit time reuse.
            if not a.retained and variant:
                spread = list(_positions(grant, a.size, blocked + scratch[a.space], width))
                available = spread or available
            address = available[min(variant, len(available) - 1)]
        bounds = grant.bounds(address, a.size)
        if (not grant.permits(address, a.size)
                or (a.retained and any(_overlap(bounds, b) for b in permanent[a.space]))):
            return None
        if a.retained:
            permanent[a.space].append(bounds)
        elif not a.incoming:
            scratch[a.space].append(bounds)
        assigned[a.id] = Reservation(
            a.id, a.band, a.space, address, a.size, bounds,
            bounds[0] if grant.guard_before else None,
            address + a.size if grant.guard_after else None,
            a.acquire, a.ready, a.release, a.incoming, a.retained,
            incoming[key].lease if a.incoming else None,
            incoming[key].ready_event if a.incoming else None)
    return tuple(assigned[a.id] for a in allocations)


def _buffers(reservations):
    return tuple(Buffer(r.id, r.range[1] - r.range[0], 1, r.acquire, r.release,
                        fixed_address=r.range[0] + (_AXIS if r.space == "cart" else 0),
                        storage=r.id.removesuffix("@0"))
                 for r in reservations)


def _input(base, prices, requests, grants, entry, boundary, known, carry, policy, budget):
    if (not isinstance(base, Graph) or not base.complete or set(grants) != set(_SPACES)
            or any(not isinstance(g, Grant) for g in grants.values())
            or not isinstance(policy, Policy) or not isinstance(budget, Budget)
            or type(budget.max_candidates) is not int or budget.max_candidates < 1
            or type(budget.address_variants) is not int or budget.address_variants < 1
            or isinstance(budget.seconds_per_candidate, bool)
            or not isfinite(budget.seconds_per_candidate) or budget.seconds_per_candidate <= 0):
        raise ValueError("invalid decision graph, grants, policy or budget")
    events = {e.id: e for e in base.events}
    if (entry not in events or boundary not in events or entry == boundary
            or events[entry].prerequisites or events[entry].service_ref is not None
            or any(e.alt_group is not None or e.kind != "op" or e.interruptible_at
                   for e in events.values())):
        raise ValueError("decision requires a root entry and fixed noninterrupting events")
    if {e.id for e in events.values() if e.service_ref is not None} != set(prices):
        raise ValueError("prices must be keyed by every priced base event")
    if not known <= events.keys() or boundary in known:
        raise ValueError("unknown route fence")
    def valid_price(q):
        return isinstance(q, Quantity) and q.unit == "cp0_tick" and q.value > 0
    catalog = {}
    incoming = {}
    for r in carry:
        key = (r.space, r.band.id)
        if (r.space not in grants or key in incoming
                or (isinstance(r.band, CatalogSpan) and
                    (not r.ready_event or not r.lease
                     or (r.space == "cart" and r.address != r.band.source)))
                or not grants[r.space].permits(r.address, _band_size(r.space, r.band))):
            raise ValueError("incoming reservation lacks a matching grant")
        bounds = grants[r.space].bounds(r.address, _band_size(r.space, r.band))
        if r.guarded_range is not None and r.guarded_range != bounds:
            raise ValueError("incoming guarded range changed")
        if any(prior.space == r.space and _overlap(bounds, grants[r.space].bounds(
                prior.address, _band_size(prior.space, prior.band)))
               for prior in incoming.values()):
            raise ValueError("incoming reservations overlap")
        incoming[key] = r
        if catalog.setdefault(r.band.id, r.band) != r.band:
            raise ValueError("incoming band identity changed")
    for group in policy.groups:
        for space in _SPACES:
            members = [incoming[space, k] for k in group if (space, k) in incoming]
            if members and (len(members) != len(group) or
                            len({m.ready_event for m in members}) != 1 or
                            members[0].ready_event is None):
                raise ValueError("incoming group lacks complete ready receipt")
    if len({r.id for r in requests}) != len(requests):
        raise ValueError("duplicate request ID")
    for r in requests:
        if (not isinstance(r.id, str) or not r.id.strip()
                or r.known_after not in known or not r.consumers
                or any(k not in events or k in (entry, boundary) for k in r.consumers)
                or len(set(r.consumers)) != len(r.consumers)
                or type(r.after_previous_join) is not bool
                or (r.sd is not None or ("cart",r.band.id) not in incoming
                    if isinstance(r.band,CatalogSpan) else not valid_price(r.sd))
                or not valid_price(r.pi)
                or (r.join is not None and not valid_price(r.join))
                or catalog.setdefault(r.band.id, r.band) != r.band):
            raise ValueError("invalid or unobserved request")
    fixed = {(space, band): addr for space, band, addr in policy.fixed_addresses}
    if (len(fixed) != len(policy.fixed_addresses)
            or any(s not in grants or type(a) is not int for (s, _), a in fixed.items())
            or any(k in fixed and fixed[k] != v.address for k, v in incoming.items())):
        raise ValueError("fixed address conflicts with incoming reservation")
    return catalog, incoming, fixed


def _build(base, prices, requests, entry, boundary, known, incoming, keep, decision,
           shared_bus, groups):
    graph_events = {}
    for event in base.events:
        deps = event.prerequisites or ((entry,) if event.id != entry else ())
        claims = event.resources
        if shared_bus and {"sd", "pi"}.intersection(claims):
            claims = _distinct((*claims, "cart_bus"))
        graph_events[event.id] = replace(event, prerequisites=deps, resources=claims)
    prices = dict(prices)
    leases = list(base.leases)
    allocations, transfers = [], []
    selected = decision + ".select"
    finish_events = [boundary, selected]
    commit = decision + ".commit"

    def add(id, op, deps, resources=(), price=None, size=None, reads=(), writes=()):
        if id in graph_events:
            raise ValueError("event ID collision: " + id)
        if price is not None:
            prices[id] = price
        quantity = None if size is None else Quantity(size, "byte", "manifest", op)
        graph_events[id] = Event(
            id, op, _distinct(deps), resources, "joint_residency",
            service_ref=id if price is not None else None, size=quantity,
            reads=reads, writes=writes)

    add(selected, "residency.select", (entry, *sorted(known)))
    reusable = {}
    specs = {}

    def allocate(space, band, ordinal, issue, ready):
        key = (space, band.id)
        carried = issue == entry
        retained = key in keep
        region = f"{decision}.{space}.{ordinal}"
        id = region + "@0"
        release = commit if retained else region + ".release"
        specs[id] = (_Allocation(id, band, space, issue, ready, release, retained, carried), [])
        if carried or retained:
            reusable[key] = id
        return id

    for idx, (key, r) in enumerate(sorted(incoming.items())):
        ready = f"{decision}.incoming.{idx}.ready"
        add(ready, "residency.carry_ready", (entry,))
        allocate(r.space, r.band, f"in.{idx}", entry, ready)

    shared = ("cart_bus",) if shared_bus else ()
    previous_join = None
    for ordinal, r in enumerate(requests):
        band = r.band
        ids = {"selection": selected}
        dependencies = (selected, r.known_after)
        issue_dependencies = (*dependencies, previous_join) if (
            r.after_previous_join and previous_join is not None
        ) else dependencies
        cart = None
        ram = reusable.get(("rdram", band.id))
        mode = "ram_hit"
        if ram is None:
            cart = reusable.get(("cart", band.id))
            mode = "cart_hit"
            if cart is None:
                if isinstance(band,CatalogSpan):
                    raise ValueError("catalog source is not acknowledged")
                mode = "fill"
                issue, ready = r.id + ".sd_issue", r.id + ".sd_ready"
                cart = allocate("cart", band, ordinal, issue, ready)
                add(issue, "sd.fill", issue_dependencies, ("sd", *shared), r.sd,
                    band.sd_bytes, writes=(cart,))
                add(ready, "cart.ready", (issue,))
                ids.update(sd_issue=issue, sd_ready=ready)
            cart_allocation = specs[cart][0]
            issue, join, ready = r.id + ".pi_issue", r.id + ".pi_join", r.id + ".ram_ready"
            ram = allocate("rdram", band, ordinal, issue, ready)
            add(issue, "pi.transfer", (*issue_dependencies, cart_allocation.ready),
                ("pi", *shared), r.pi, band.pi_bytes, reads=(cart,), writes=(ram,))
            add(join, "pi.join", (issue,), ("cpu",) if r.join else (), r.join,
                reads=(cart, ram))
            add(ready, "rdram.ready", (join,))
            specs[cart][1].append(join)
            ids.update(pi_issue=issue, pi_join=join)
            previous_join = join
        ram_allocation = specs[ram][0]
        ids.update(ram_ready=ram_allocation.ready, ram_release=ram_allocation.release)
        if cart is not None:
            cart_allocation = specs[cart][0]
            ids.update(cart_ready=cart_allocation.ready, cart_release=cart_allocation.release)
        previous = ()
        for consumer in r.consumers:
            event = graph_events[consumer]
            graph_events[consumer] = replace(
                event, prerequisites=_distinct(
                    (*event.prerequisites, *dependencies, ram_allocation.ready, *previous)),
                reads=_distinct((*event.reads, ram)))
            previous = (consumer,)
        specs[ram][1].extend(r.consumers)
        transfers.append(Transfer(r.id, band, mode, cart, ram, r.consumers, ids))

    if not keep <= reusable.keys():
        # For example, a RAM hit does not populate an absent cart copy.
        return None
    evictions = []
    keep_deps = []
    for allocation, users in specs.values():
        dependencies = (allocation.ready, *users)
        if allocation.retained:
            keep_deps.extend(dependencies)
        else:
            if allocation.incoming:
                dependencies = (*dependencies, selected)
                evictions.append(allocation.id)
            op = "residency.evict" if allocation.incoming else f"{allocation.space}.release"
            add(allocation.release, op, dependencies)
            finish_events.append(allocation.release)
        allocations.append(allocation)
        leases.append(Lease(allocation.id.removesuffix("@0"), 0, allocation.acquire,
                            allocation.release))
    grouped_ready = []
    for space in _SPACES:
        for index, group in enumerate(groups):
            if all((space, band) in keep for band in group):
                ids = tuple(reusable[space, band] for band in group)
                ready = f"{decision}.{space}.group.{index}.ready"
                add(ready, "residency.group_ready", tuple(specs[id][0].ready for id in ids))
                keep_deps.append(ready)
                grouped_ready.append(GroupReady(space, tuple(group), ids, ready))
    # A base sink such as native down or another already-modeled operation
    # must complete before carry can be published.
    depended = {dep for event in graph_events.values() for dep in event.prerequisites}
    base_sinks = [e.id for e in base.events if e.id not in depended]
    add(commit, "residency.commit", (*finish_events, *keep_deps, *base_sinks))
    graph = Graph(tuple(graph_events.values()), tuple(leases), complete=True)
    return graph, prices, tuple(allocations), tuple(transfers), tuple(evictions), tuple(grouped_ready)


def _bind_release_order(graph, reservations, witness):
    """Materialize the solver's address-order choices for runtime lowering."""
    follows = {}
    for i, left in enumerate(reservations):
        for right in reservations[:i]:
            if left.space != right.space or not _overlap(left.range, right.range):
                continue
            before, after = sorted((left, right), key=lambda r: witness[r.acquire].start)
            follows.setdefault(after.acquire, []).append(before.release)
    return replace(graph, events=tuple(replace(
        e, prerequisites=_distinct((*e.prerequisites, *follows.get(e.id, ()))))
        if e.id in follows else e for e in graph.events))


def _traffic(transfers):
    fills = [r.band for r in transfers if r.mode == "fill"]
    copies = [r.band for r in transfers if r.mode != "ram_hit"]
    return Traffic(len(fills), sum(b.sd_sectors for b in fills), sum(b.sd_bytes for b in fills),
                   len(copies), sum(b.pi_bytes for b in copies), sum(b.valid_bytes for b in copies),
                   sum(r.mode == "cart_hit" for r in transfers),
                   sum(r.mode == "ram_hit" for r in transfers))


def _bindings(transfers, reservations, groups):
    bound = {}
    placed = {r.id: r for r in reservations}
    for r in reservations:
        for id in _distinct((r.acquire, r.ready, r.release)):
            bound.setdefault(id, {}).setdefault("leases", []).append(asdict(r))
    for transfer in transfers:
        for kind, id in transfer.events.items():
            if kind != "selection":
                bound.setdefault(id, {}).setdefault("requests", []).append({
                    "id": transfer.id, "event": kind, "mode": transfer.mode,
                    "band": asdict(transfer.band), "cart": transfer.cart, "ram": transfer.ram,
                    "pi_source": None if transfer.cart is None else
                    placed[transfer.cart].address + transfer.band.pi_offset,
                    "consumers": transfer.consumers})
        for id in transfer.consumers:
            bound.setdefault(id, {}).setdefault("consumes", []).append(transfer.ram)
    for group in groups:
        bound.setdefault(group.ready, {})["group"] = asdict(group)
    return bound


def _published_ready(groups):
    return {id: g.ready for g in groups for id in g.reservations}


def verify_plan(plan, grants, *, carry=()):
    """Independently check physical ranges, carry, and canonical timing leases."""
    graph = plan.graph
    leases = {f"{r.region}@{r.generation}": r for r in graph.leases}
    events = {e.id: e for e in graph.events}
    placed = {r.id: r for r in plan.reservations}
    received = {}
    for r in carry:
        key = (r.space, r.band)
        if key in received:
            raise ValueError("duplicate incoming carry")
        grant = grants.get(r.space)
        if grant is None or (r.guarded_range is not None and
                r.guarded_range != grant.bounds(r.address, _band_size(r.space, r.band))):
            raise ValueError("incoming guarded range changed")
        received[key] = (r.address, r.lease, r.ready_event)
    outgoing = {(r.space, r.band): (r.address, r.lease, r.ready_event, r.guarded_range)
                for r in plan.next_carry}
    if len(outgoing) != len(plan.next_carry):
        raise ValueError("duplicate outgoing carry")
    incoming, retained = {}, {}
    evicted = set()
    ready_by_id = _published_ready(plan.groups)
    commit = plan.decision + ".commit"
    for group in plan.groups:
        members = [placed[id] for id in group.reservations]
        if (len(group.reservations) != len(set(group.reservations))
                or tuple(r.band.id for r in members) != group.band_ids
                or any(r.space != group.space or not r.retained for r in members)
                or {r.ready for r in members} != set(events[group.ready].prerequisites)
                or group.ready not in events[commit].prerequisites):
            raise ValueError("invalid all-band readiness")
    if len(placed) != len(plan.reservations):
        raise ValueError("duplicate physical reservation")
    for r in plan.reservations:
        grant = grants.get(r.space)
        lease = leases.get(r.id)
        if (grant is None or not grant.permits(r.address, r.size)
                or r.size != _band_size(r.space, r.band)
                or r.range != grant.bounds(r.address, r.size)
                or r.guard_before != (r.range[0] if grant.guard_before else None)
                or r.guard_after != (r.address + r.size if grant.guard_after else None)
                or lease is None or (lease.acquire, lease.release) != (r.acquire, r.release)
                or r.ready not in events):
            raise ValueError("invalid physical reservation: " + r.id)
        if r.incoming:
            if plan.witness[r.acquire] != Interval(0, 0):
                raise ValueError("incoming reservation is not live at entry")
            incoming[(r.space, r.band)] = (r.address, r.prior_lease, r.prior_ready)
            if not r.retained:
                evicted.add(r.id)
        if r.retained:
            if r.release != plan.decision + ".commit":
                raise ValueError("retained reservation has a premature release")
            retained[(r.space, r.band)] = (
                r.address, r.id, ready_by_id.get(r.id, r.ready), r.range)
    if (incoming != received or retained != outgoing
            or evicted != set(plan.evictions) or _traffic(plan.transfers) != plan.traffic):
        raise ValueError("carry or transfer accounting mismatch")
    for t in plan.transfers:
        ram = placed[t.ram]
        cart = placed[t.cart] if t.cart is not None else None
        ids = t.events
        if (ram.space != "rdram" or ram.band != t.band
                or ids.get("ram_ready") != ram.ready or ids.get("ram_release") != ram.release
                or t.mode not in ("fill", "cart_hit", "ram_hit")
                or (t.mode == "ram_hit") != (cart is None)
                or any(ram.id not in events[id].reads or ram.ready not in events[id].prerequisites
                       for id in t.consumers)):
            raise ValueError("invalid transfer or consumer binding: " + t.id)
        if cart is not None:
            pi, join = events[ids["pi_issue"]], events[ids["pi_join"]]
            if (cart.band != t.band or cart.space != "cart"
                    or cart.id not in pi.reads or cart.id not in join.reads
                    or ram.id not in pi.writes or ram.id not in join.reads
                    or cart.ready not in pi.prerequisites or pi.id not in join.prerequisites
                    or join.id not in events[ram.ready].prerequisites
                    or pi.size is None or pi.size.value != t.band.pi_bytes
                    or ids.get("cart_ready") != cart.ready
                    or ids.get("cart_release") != cart.release):
                raise ValueError("invalid PI handoff: " + t.id)
            if t.mode == "fill":
                sd = events[ids["sd_issue"]]
                if (cart.id not in sd.writes or sd.id != cart.acquire
                        or sd.id not in events[cart.ready].prerequisites
                        or ids.get("sd_ready") != cart.ready
                        or sd.size is None or sd.size.value != t.band.sd_bytes):
                    raise ValueError("invalid SD handoff: " + t.id)
    makespan = verify_joint_placement(
        graph, {}, plan.witness, _buffers(plan.reservations), _CAPACITY,
        plan.result.placement, event_prices=plan.event_prices)
    if makespan != plan.result.makespan:
        raise ValueError("witness makespan mismatch")
    for i, left in enumerate(plan.reservations):
        for right in plan.reservations[:i]:
            if left.space == right.space and _overlap(left.range, right.range):
                first, second = sorted((left, right), key=lambda r: plan.witness[r.acquire].start)
                if first.release not in events[second.acquire].prerequisites:
                    raise ValueError("missing runtime address reuse edge")
    return makespan


def plan_decision(base, prices, requests, grants, *, entry, boundary, decision,
                  known, carry=(), policy=Policy(), budget=Budget(), shared_bus=True):
    """Solve one admitted wave. No future routes or timing samples are inputs.

    `known` is the set of already-observed route fence IDs, not predicted
    availability. Entry is a zero-duration root and boundary a completion
    fence. Grants exclude unrelated live console/cartridge allocations.
    """
    if not isinstance(decision, str) or not decision.strip() or type(shared_bus) is not bool:
        raise ValueError("invalid decision ID or bus policy")
    requests, known, carry = tuple(requests), frozenset(known), tuple(carry)
    catalog, incoming, fixed = _input(base, prices, requests, grants, entry, boundary,
                                     known, carry, policy, budget)
    best, tried, unknown = None, 0, 0
    layouts = set()
    for keep in _goals(policy, catalog, incoming, requests):
        built = _build(base, prices, requests, entry, boundary, known, incoming, keep,
                       decision, shared_bus, policy.groups)
        if built is None:
            continue
        graph, all_prices, allocations, transfers, evictions, groups = built
        for variant in range(budget.address_variants):
            if tried >= budget.max_candidates:
                break
            placed = _assign(allocations, grants, incoming, fixed, variant,
                             budget.address_variants)
            if placed is None:
                continue
            layout = (frozenset(keep), tuple(r.address for r in placed))
            if layout in layouts:
                continue
            layouts.add(layout)
            tried += 1
            result = solve(graph, {}, event_prices=all_prices, buffers=_buffers(placed),
                           capacity=_CAPACITY, time_limit_seconds=budget.seconds_per_candidate)
            if result.witness is None:
                unknown += _unresolved(result)
                continue
            # All events follow the zero-duration entry through the base roots.
            offset = result.witness[entry].start
            if offset:
                result = replace(result, witness={k: Interval(v.start - offset, v.end - offset)
                    for k, v in result.witness.items()}, makespan=result.makespan - offset)
            fixed_graph = _bind_release_order(graph, placed, result.witness)
            published = _published_ready(groups)
            next_carry = tuple(Resident(r.space, r.band, r.address, r.id,
                                        published.get(r.id, r.ready), r.range)
                               for r in placed if r.retained)
            traffic = _traffic(transfers)
            candidate = PlanResult(decision, policy.mode, fixed_graph, all_prices,
                                   _bindings(transfers, placed, groups), result, transfers, placed,
                                   evictions, groups, next_carry, traffic, tried)
            verify_plan(candidate, grants, carry=carry)
            # Online admits as many ranked units as possible for the next wave,
            # then chooses modeled completion and observable traffic.
            score = (-len(keep), result.makespan, traffic.sd_bytes, traffic.pi_bytes)
            if best is None or score < best[0]:
                best = (score, candidate)
        if tried >= budget.max_candidates:
            break
    return _finish_search(best, tried, unknown)


def tbrf_control(placement, score):
    """Reconcile fixed TBRF pins with the physical b18 traffic receipt.

    The returned geometry is conditional historical evidence. It does not
    enter plan_decision as a live grant.
    """
    if (placement["schema"] != "tick-v8-tbrf-resident-control-v1"
            or placement["case"] != "b18"
            or placement["source_guest_grant_applies_to_sibling"]
            or placement["policy"] != "prefill_fanout_descending_expert_id_ascending"):
        raise ValueError("unexpected TBRF control contract")
    receipt = score["captures"]["staged-resident-frequency"]["result"]
    if not receipt["physical"]:
        raise ValueError("TBRF receipt must be physical")
    prefill = receipt["phases"][1]
    pin_masks = prefill["resident_expert"]["pin"]
    cart_windows = tuple(map(tuple, placement["cart_windows"]))
    scratch = placement["miss_scratch"]
    scratch_range = (scratch["cart_offset"], scratch["cart_offset"] + scratch["capacity"])
    conditional = Grant(cart_windows, (), align=1, guard_before=0, guard_after=0)
    packed_lba = receipt["packed"]["lba"]
    groups, band_ids, guarded_spans = {}, set(), []
    for expert in placement["placement"]:
        layer, expert_id = expert["layer"], expert["expert"]
        key = (layer, expert_id)
        lo, hi = expert["slot"]
        pre, post = expert["guards"]
        band_cursor = pre + 4
        if (key in groups or not (lo <= pre < band_cursor <= post == hi)
                or not conditional.permits(pre, post + 4 - pre)
                or _overlap((pre, post + 4), scratch_range)
                or any(_overlap((pre, post + 4), other) for other in guarded_spans)):
            raise ValueError("invalid historical TBRF guarded placement")
        guarded_spans.append((pre, post + 4))
        group_count, group_bytes, fill_events = 0, 0, set()
        for row in expert["bands"]:
            b = Band(row["id"], placement["packed_zhash"], layer, expert_id,
                     row["role"], row["row"], row["file_offset"], row["lba"],
                     row["sd_sectors"], row["pi_bytes"], row["valid_bytes"])
            if (b.id in band_ids or row["cart_offset"] != band_cursor
                    or b.file_offset // 512 != row["file_sector"]
                    or packed_lba + row["file_sector"] != b.lba
                    or b.file_offset + b.sd_bytes > receipt["packed"]["n"] * 512
                    or set(row["prefill_pi_after"]) != {row["fill_event"]}
                    or set(row["decode_pi_after"]) != {expert["ready_event"]}):
                raise ValueError("inconsistent TBRF image band or ready edge")
            band_ids.add(b.id)
            fill_events.add(row["fill_event"])
            group_count += 1
            group_bytes += b.sd_bytes
            band_cursor += b.sd_bytes
        if band_cursor > post or fill_events != set(expert["ready_after"]):
            raise ValueError("incomplete TBRF expert readiness")
        groups[key] = (group_count, group_bytes)
    pins = {(layer, e) for layer, mask in enumerate(pin_masks)
            for e in range(mask.bit_length()) if mask & (1 << e)}
    fills = sum(c for c, _ in groups.values())
    fill_bytes = sum(b for _, b in groups.values())
    if (pins != groups.keys() or fills != prefill["resident_expert"]["fills"]
            or fill_bytes != prefill["resident_expert"]["fill_bytes"]):
        raise ValueError("TBRF placement disagrees with physical prefill pins")
    steps = []
    for phase in receipt["phases"][2:]:
        observed = phase["resident_expert"]
        hits = [groups[layer, expert] for layer, expert in pins
                if observed["used"][layer] & (1 << expert)]
        hit_bands, hit_bytes = sum(c for c, _ in hits), sum(b for _, b in hits)
        if (observed["pin"] != pin_masks or observed["fills"] != 0
                or (hit_bands, hit_bytes) != (observed["hits"], observed["hit_bytes"])):
            raise ValueError("TBRF fixed pin replay disagrees with physical hits")
        steps.append({"phase": phase["i"], "sd_calls": phase["sd_calls"],
                      "sd_bytes": phase["sd_bytes"], "pi_bytes": phase["pi_bytes"],
                      "expert_hits": len(hits), "hit_bands": hit_bands,
                      "hit_bytes": hit_bytes,
                      "scratch_only_modeled_sd_calls": phase["sd_calls"] + hit_bands,
                      "scratch_only_modeled_sd_bytes": phase["sd_bytes"] + hit_bytes})
    totals = {key: sum(s[key] for s in steps) for key in steps[0] if key != "phase"}
    return {
        "schema": "t64.tick.tbrf-control-traffic.v1", "policy": placement["policy"],
        "case": placement["case"], "image": placement["packed_zhash"],
        "geometry_is_conditional": True,
        "prefill": {"pins": len(pins), "fills": fills, "fill_bytes": fill_bytes,
                    "sd_calls": prefill["sd_calls"], "sd_bytes": prefill["sd_bytes"],
                    "pi_bytes": prefill["pi_bytes"]},
        "steps": steps, "decode_total": totals,
        "physical_source": "TBRF score.json",
        "counterfactual_source": "same observed demand with pinned SD fills restored",
    }


# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
