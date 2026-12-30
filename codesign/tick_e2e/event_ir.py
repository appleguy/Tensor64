"""Immutable dependency graph and explicit service binding for Tick and CP-SAT.

The graph contains no implicit schedule, inferred durations or resource order.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping

from .inventory import Quantity
from .spec import UnpricedService


class IncompleteGraphError(ValueError):
    """Partial recipes must not be scheduled as full-token executions."""


@dataclass(frozen=True)
class FixedPointFormat:
    """Optional exact fixed-point storage/quantization metadata, not a cost.

    Value is (code - zero_point) * 2**(-fraction_bits). This record does
    not specify accumulator or kernel semantics; bind a separate contract for
    those before claiming numerical equivalence.
    """
    signed: bool
    storage_bits: int
    fraction_bits: int
    zero_point: int
    rounding: str
    overflow: str

    def __post_init__(self):
        if (type(self.signed) is not bool or type(self.storage_bits) is not int
                or not 1 <= self.storage_bits <= 64
                or type(self.fraction_bits) is not int or not 0 <= self.fraction_bits <= 64
                or type(self.zero_point) is not int
                or self.rounding not in ('nearest_ties_even', 'nearest_ties_away', 'floor', 'toward_zero')
                or self.overflow not in ('saturate', 'wrap', 'error')):
            raise ValueError('invalid fixed-point format')
        low = -(1 << (self.storage_bits - 1)) if self.signed else 0
        high = (1 << (self.storage_bits - int(self.signed))) - 1
        if not low <= self.zero_point <= high:
            raise ValueError('zero point outside storage range')


def _bad_text(*values):
    return any(not isinstance(x, str) or not x.strip() for x in values)


@dataclass(frozen=True)
class Conversion:
    """Optional metadata: this event converts between number formats on a unit."""
    unit: str
    format_in: str
    format_out: str
    bytes: int

    def __post_init__(self):
        if _bad_text(self.unit, self.format_in, self.format_out) or type(self.bytes) is not int or self.bytes < 0:
            raise ValueError('invalid conversion')


@dataclass(frozen=True)
class Handoff:
    """Optional metadata: this event moves data between units (e.g. CPU <-> RSP)."""
    src_unit: str
    dst_unit: str
    format: str
    bytes: int

    def __post_init__(self):
        if (_bad_text(self.src_unit, self.dst_unit, self.format) or self.src_unit == self.dst_unit
                or type(self.bytes) is not int or self.bytes < 0):
            raise ValueError('invalid handoff')


@dataclass(frozen=True)
class Event:
    id: str
    operation: str
    prerequisites: tuple[str, ...]
    resources: tuple[str, ...]
    source: str
    service_ref: str | None = None
    size: Quantity | None = None
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    kind: str = "op"
    triggered_by: str | None = None
    interruptible_at: tuple[int, ...] = ()
    priority: int = 0
    alt_group: str | None = None
    alt_choice: str | None = None
    unit: str | None = None
    number_format: str | None = None
    fixed_point: FixedPointFormat | None = None
    conversion: Conversion | None = None
    handoff: Handoff | None = None


@dataclass(frozen=True)
class Lease:
    """One generation's ownership of an independently reusable region."""
    region: str
    generation: int
    acquire: str
    release: str


@lru_cache(maxsize=16)
def _validate_lifetimes(topology, lifetimes):
    """Validate the immutable subset independent of per-event pricing."""
    by_id = {event_id: deps for event_id, deps, _, _ in topology}
    if len(by_id) != len(topology):
        raise ValueError('duplicate event id')
    indegree = {}
    children = defaultdict(list)
    for event_id, deps, _, _ in topology:
        indegree[event_id] = len(deps)
        for dep in deps:
            if dep not in by_id:
                raise ValueError(f'missing prerequisite: {dep}')
            children[dep].append(event_id)
    ready = deque(k for k, n in indegree.items() if n == 0)
    rank = {}
    while ready:
        key = ready.popleft()
        rank[key] = len(rank)
        for child in children[key]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(rank) != len(topology):
        raise ValueError('dependency cycle')

    # Bound the temporary quadratic bitset storage. Large graphs keep the
    # original rank-pruned walks. Unleased graphs need no reachability table.
    ancestors = {}
    if lifetimes and len(rank) <= 8192:
        for node, position in rank.items():
            mask = 1 << position
            for dependency in by_id[node]:
                mask |= ancestors[dependency]
            ancestors[node] = mask

    def precedes(before, after):
        if ancestors:
            return bool(ancestors[after] & (1 << rank[before]))
        todo = [after]; seen = set()
        while todo:
            current = todo.pop()
            if current == before:
                return True
            if current not in seen and rank[current] >= rank[before]:
                seen.add(current)
                todo.extend(by_id[current])
        return False
    regions = defaultdict(list)
    lease_ids = {}
    for region, generation, acquire, release in lifetimes:
        lease = Lease(region, generation, acquire, release)
        if lease.acquire not in by_id or lease.release not in by_id:
            raise ValueError('invalid lease')
        if not precedes(lease.acquire, lease.release):
            raise ValueError('lease release does not follow acquisition')
        key = f'{lease.region}@{lease.generation}'
        if key in lease_ids:
            raise ValueError('duplicate lease identity')
        lease_ids[key] = lease
        regions[lease.region].append(lease)
    for leases in regions.values():
        leases.sort(key=lambda x: x.generation)
        if len({x.generation for x in leases}) != len(leases):
            raise ValueError('duplicate lease generation')
        for earlier, later in zip(leases, leases[1:]):
            if not precedes(earlier.release, later.acquire):
                raise ValueError('region reused before prior release')

    accesses = defaultdict(list)
    for event_id, _, reads, writes in topology:
        for key in set(reads + writes):
            if key not in lease_ids:
                raise ValueError(f'access to unknown lease: {key}')
            accesses[key].append(event_id)
    # Check all accesses in a generation against its acquisition and
    # final-consumer fence, without inferring safety from declaration order.
    for key, lease in lease_ids.items():
        if not accesses[key]:
            continue
        # Fine-grained scratch leases typically have only one or two
        # readers; walking the entire remaining token for each such lease
        # is quadratic in tile count. Use short predecessor walks instead.
        if ancestors or len(accesses[key]) <= 4:
            if any(not precedes(lease.acquire, node) or not precedes(node, lease.release)
                   for node in accesses[key]):
                raise ValueError(f'access outside lease lifetime: {key}')
            continue
        # Stop as soon as all actual accesses are reached. Topological
        # ranks also exclude nodes beyond the last target in each walk;
        # this preserves reachability while avoiding repeated full-token
        # traversals for many expanded scratch and resident leases.
        targets = set(accesses[key])
        after = set(); pending = [lease.acquire]; remaining = set(targets)
        max_rank = max(rank[node] for node in targets)
        while pending and remaining:
            node = pending.pop()
            if node not in after and rank[node] <= max_rank:
                after.add(node); remaining.discard(node); pending.extend(children[node])
        if remaining:
            raise ValueError(f'access outside lease lifetime: {key}')
        before = set(); pending = [lease.release]; remaining = set(targets)
        min_rank = min(rank[node] for node in targets)
        while pending and remaining:
            node = pending.pop()
            if node not in before and rank[node] >= min_rank:
                before.add(node); remaining.discard(node); pending.extend(by_id[node])
        if remaining:
            raise ValueError(f'access outside lease lifetime: {key}')


@dataclass(frozen=True)
class Graph:
    events: tuple[Event, ...]
    leases: tuple[Lease, ...] = ()
    complete: bool = False
    omissions: tuple[str, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.events, tuple) or not isinstance(self.leases, tuple)
                or type(self.complete) is not bool or not isinstance(self.omissions, tuple)
                or any(not isinstance(x, str) or not x.strip() for x in self.omissions)
                or (self.complete and self.omissions)
                or any(not isinstance(e, Event) for e in self.events)
                or any(not isinstance(lease, Lease) for lease in self.leases)):
            raise ValueError('graph must contain immutable event and lease tuples')
        for event in self.events:
            if any(not isinstance(x, str) or not x.strip() for x in
                   (event.id, event.operation, event.source)):
                raise ValueError('event requires id, operation and source')
            for refs in (event.prerequisites, event.resources, event.reads, event.writes):
                if not isinstance(refs, tuple) or any(not isinstance(x, str) or not x.strip() for x in refs):
                    raise ValueError('event references must be immutable nonempty strings')
            if event.kind not in ('op', 'isr') or type(event.priority) is not int or event.priority != (1 if event.kind == 'isr' else 0):
                raise ValueError('invalid event kind or priority')
            if (not isinstance(event.interruptible_at, tuple) or
                    any(type(x) is not int or x <= 0 for x in event.interruptible_at) or
                    tuple(sorted(set(event.interruptible_at))) != event.interruptible_at or
                    (event.interruptible_at and (event.kind != 'op' or event.resources != ('cpu',)))):
                raise ValueError('invalid interrupt checkpoints')
            if event.kind == 'isr':
                if (event.resources != ('cpu',) or not event.triggered_by or
                        event.prerequisites != (event.triggered_by,) or event.interruptible_at):
                    raise ValueError('ISR requires only its trigger as prerequisite and CPU service')
            elif event.triggered_by is not None:
                raise ValueError('only ISR may have a trigger')
            if ((event.alt_group is None) != (event.alt_choice is None) or
                    any(not isinstance(x, str) or not x.strip() for x in (event.alt_group, event.alt_choice) if x is not None)):
                raise ValueError('invalid alternative')
            if any(not isinstance(x, str) or not x.strip() for x in (event.unit, event.number_format) if x is not None):
                raise ValueError('invalid unit or number format')
            if event.fixed_point is not None and not isinstance(event.fixed_point, FixedPointFormat):
                raise ValueError('invalid fixed-point metadata')
            if ((event.conversion is not None and not isinstance(event.conversion, Conversion))
                    or (event.handoff is not None and not isinstance(event.handoff, Handoff))):
                raise ValueError('invalid conversion or handoff metadata')
            if event.service_ref is not None and (not isinstance(event.service_ref, str) or not event.service_ref.strip()):
                raise ValueError('invalid service reference')
            if event.size is not None and (not isinstance(event.size, Quantity) or event.size.unit != 'byte'):
                raise ValueError('event size must be a byte quantity')
            if len(set(event.prerequisites)) != len(event.prerequisites):
                raise ValueError('duplicate prerequisite')
            if len(set(event.resources)) != len(event.resources):
                raise ValueError('duplicate resource')
            if event.resources and not event.service_ref:
                raise ValueError('resource work requires service reference')
        for lease in self.leases:
            if (any(not isinstance(x, str) or not x.strip()
                    for x in (lease.region, lease.acquire, lease.release))
                    or type(lease.generation) is not int or lease.generation < 0):
                raise ValueError('invalid lease')
        topology = tuple((e.id, e.prerequisites, e.reads, e.writes) for e in self.events)
        lifetimes = tuple((l.region, l.generation, l.acquire, l.release) for l in self.leases)
        _validate_lifetimes(topology, lifetimes)

    def validate_presence(self, present: set[str]) -> None:
        """Ensure selected accesses retain their corresponding lease."""
        accesses = {key for e in self.events if e.id in present for key in e.reads + e.writes}
        for lease in self.leases:
            acquired = lease.acquire in present
            if acquired != (lease.release in present):
                raise ValueError('alternative leaves an unclosed lease')
            if not acquired:
                key = f'{lease.region}@{lease.generation}'
                if key in accesses:
                    raise ValueError(f'present access to absent lease: {key}')

    def bind_services(self, prices: Mapping[str, Quantity]) -> dict[str, Quantity]:
        """No scheduling is allowed when any required service is unpriced."""
        result = {}
        for event in self.events:
            if event.service_ref is None:
                continue
            price = prices.get(event.service_ref)
            if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
                raise UnpricedService(event.service_ref)
            result[event.id] = price
        if not self.complete:
            raise IncompleteGraphError('partial graph is not a full-token execution: ' + ', '.join(self.omissions))
        return result
