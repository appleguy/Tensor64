"""Placement and versioning for observed history, independent of transport."""
from dataclasses import dataclass
from graphlib import TopologicalSorter

from codesign.tick_e2e.verify_schedule import verify_schedule


@dataclass(frozen=True)
class Site:
    name: str
    # A stored row per lane per position. Lanes can be heads or packed streams.
    lanes: tuple[str, ...]
    row_bytes: int
    positions_per_row: int = 1
    stride_bytes: int = 0


@dataclass(frozen=True)
class Layout:
    capacity: int
    # In architecture site/lane order. The linked envelope for each lane.
    bases: tuple[int, ...]
    envelopes: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Step:
    site: str
    position: int
    append: str
    read: str | None = None
    # First position of the history consumed by this query.
    first: int = 0


@dataclass(frozen=True)
class Version:
    epoch: str
    layout: Layout
    next_positions: tuple[int, ...]
    sites: tuple[Site, ...]


@dataclass(frozen=True)
class Lease:
    site: str
    position: int
    epoch: str
    spans: tuple
    acquire: str
    release: str
    readers: tuple


@dataclass(frozen=True)
class Owner:
    span: tuple[int, int]
    acquire: str
    release: str


def graph_sites(description):
    """Read explicit storage metadata on attention calls in a GraphDescription."""
    sites = {}
    for call in description.calls:
        meta = call.attributes.get("kv_history")
        if meta is None:
            continue
        site = Site(meta["site"], tuple(meta["lanes"]), meta["row_bytes"],
                    meta.get("positions_per_row", 1), meta.get("stride_bytes", 0))
        if sites.setdefault(site.name, site) != site:
            raise ValueError("inconsistent history site")
    return tuple(sites.values())


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def storage(sites, layout):
    """Unique occupied rows, including padding internal to a packed row."""
    for site in sites:
        count = (layout.capacity + site.positions_per_row - 1) // site.positions_per_row
        for _ in site.lanes:
            yield site.row_bytes, site.stride_bytes or site.row_bytes, count


def choose(sites, layouts, *, budget, required, occupied=(), prior=None):
    """Exactly rank caller-admitted geometries by capacity and footprint."""
    sites, occupied = tuple(sites), tuple(occupied)
    if (not sites or len({s.name for s in sites}) != len(sites)
            or (prior and prior.sites != sites)
            or any(not s.lanes or len(set(s.lanes)) != len(s.lanes) or s.row_bytes <= 0
                   or s.positions_per_row < 1
                   or (s.stride_bytes and s.stride_bytes < s.row_bytes)
                   for s in sites) or required < 1 or budget < 1):
        raise ValueError("invalid history demand")
    lane_count = sum(len(s.lanes) for s in sites)
    ranked = []
    for index, layout in enumerate(layouts):
        if len(layout.bases) != lane_count or len(layout.envelopes) != lane_count:
            raise ValueError("incomplete history geometry")
        if type(layout.capacity) is not int or layout.capacity < required or (prior and any(prior.next_positions)
                                          and prior.layout != layout):
            continue
        rows = tuple(storage(sites, layout))
        spans = []
        valid = True
        for a, (lo, hi), (width, stride, count) in zip(layout.bases, layout.envelopes, rows):
            if type(a) is not int or not 0 <= lo <= a <= a + (count - 1) * stride + width <= hi:
                valid = False
                break
            spans.extend((a + i * stride, a + i * stride + width) for i in range(count))
        spans.sort()
        if (not valid or sum(b - a for a, b in spans) > budget
                or any(b > c for (_, b), (c, _) in zip(spans, spans[1:]))
                or any(_overlap(span, other) for span in spans for other in occupied)):
            continue
        ranked.append((-layout.capacity, index, layout))
    if not ranked:
        raise ValueError("no legal history geometry within budget")
    return min(ranked)[2]


def bind(sites, layout, graph, prices, witness, steps, *, epoch, entry, boundary,
         prior=None, occupied=()):
    """Bind observed appends and exact reads. Carry keeps history live at boundary."""
    verify_schedule(graph, prices, witness)
    sites, steps, occupied = tuple(sites), tuple(steps), tuple(occupied)
    deps = {e.id: set(e.prerequisites) for e in graph.events}
    # Propagate only relevant fence bits, not the graph's full transitive closure.
    fences = {entry, boundary}
    for step in steps:
        fences.add(step.append)
        if step.read is not None:
            fences.add(step.read)
    for obj in occupied:
        fences.update((obj.acquire, obj.release))
    if not fences <= deps.keys():
        raise ValueError("unknown history fence")
    bits = {key: 1 << i for i, key in enumerate(fences)}
    ancestors = {}
    for event in TopologicalSorter(deps).static_order():
        seen = 0
        for p in deps[event]:
            seen |= ancestors[p] | bits.get(p, 0)
        ancestors[event] = seen

    def before(a, b):
        return a == b or bool(bits[a] & ancestors[b])

    if not epoch or entry == boundary or not before(entry, boundary):
        raise ValueError("invalid history epoch or fences")
    if any(not 0 <= o.span[0] < o.span[1] or not before(o.acquire, o.release)
           for o in occupied):
        raise ValueError("invalid external owner lifetime")
    if prior and (prior.epoch != epoch or prior.layout != layout or prior.sites != sites
                  or len(prior.next_positions) != len(sites)):
        raise ValueError("stale or relocated history")
    choose(sites, (layout,), budget=sum(width * count for width, _, count in storage(sites, layout)),
           required=1, prior=prior)
    cursors = list(prior.next_positions if prior else (0,) * len(sites))
    if any(p < 0 or p > layout.capacity for p in cursors):
        raise ValueError("invalid history cursor")
    indices = {s.name: i for i, s in enumerate(sites)}
    starts = {}
    lane = 0
    for site in sites:
        starts[site.name] = layout.bases[lane:lane + len(site.lanes)]
        lane += len(site.lanes)
    live, reads, used_events = {}, [], set()
    last = {s.name: entry for s in sites}
    for site, count in zip(sites, cursors):
        for pos in range(count):
            live[site.name, pos] = [entry, []]
    for s in steps:
        i = indices[s.site]
        if (s.position != cursors[i] or not 0 <= s.position < layout.capacity
                or s.append in (entry, boundary) or s.append in used_events
                or not before(last[s.site], s.append) or not before(s.append, boundary)):
            raise ValueError("overlapping, skipped or unordered history append")
        used_events.add(s.append)
        live[s.site, s.position] = [s.append, []]
        cursors[i] += 1
        last[s.site] = s.append
        if s.read is None:
            continue
        if (not 0 <= s.first <= s.position or s.read in used_events
                or s.read in (entry, boundary) or not before(s.append, s.read)
                or not before(s.read, boundary)):
            raise ValueError("unavailable history read")
        used_events.add(s.read)
        last[s.site] = s.read
        rows = range(s.first, s.position + 1)
        for pos in rows:
            live[s.site, pos][1].append(s.read)
        reads.append((s.site, s.read, s.first, s.position + 1))
    leases = []
    for (name, pos), (event, readers) in live.items():
        site = sites[indices[name]]
        offset = (pos // site.positions_per_row) * (site.stride_bytes or site.row_bytes)
        spans = tuple((a + offset, a + offset + site.row_bytes) for a in starts[name])
        if any(not (bits[o.release] & ancestors[event])
               and any(_overlap(span, o.span) for span in spans) for o in occupied):
            raise ValueError("live history overlaps external owner")
        leases.append(Lease(name, pos, epoch, spans, event, boundary, tuple(readers)))
    return Version(epoch, layout, tuple(cursors), sites), tuple(leases), tuple(reads)

# physical-memory · Codex GPT-6 · 01a2c2ee-ba17-7383-96e0-4ad9f27eedcf · trial-r79.1
