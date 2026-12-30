"""Bind admitted V8 consumers to the architecture-neutral Tick planner."""
from dataclasses import dataclass

from ..tick_e2e.event_ir import Event, Graph
from ..tick_e2e import horizon_residency, memory_model
from ..tick_e2e.joint_residency import (
    Band, Budget, Policy, Request, SearchIncomplete, plan_decision,
)
from ..tick_e2e.workload import ModelWorkload


@dataclass(frozen=True)
class ExpertBand:
    band: Band
    rows: int
    cols: int
    format: str


@dataclass(frozen=True)
class ProjectionGeometry:
    lookup_role: int
    role: str
    output_rows: int
    input_cols: int
    band_rows: int


DEPLOYED_EXPERT_GEOMETRY = (
    ProjectionGeometry(5, "gate", 512, 768, 64),
    ProjectionGeometry(6, "up", 512, 768, 64),
    ProjectionGeometry(7, "down", 768, 512, 64),
)


def bind_expert_bands(entries, *, image, sector_lba, geometry=DEPLOYED_EXPERT_GEOMETRY):
    """Adapt deployed lookup entries using a caller-verified FAT extent map.

    sector_lba(first_sector, count) resolves an entire contiguous backing span
    and must reject missing or fragmented coverage for that span.
    """
    by_expert = {}
    roles = {shape.lookup_role: shape for shape in geometry}
    if (not geometry or len(roles) != len(geometry)
            or len({shape.role for shape in geometry}) != len(geometry)
            or any(min(shape.output_rows, shape.input_cols, shape.band_rows) <= 0
                   for shape in geometry)):
        raise ValueError("invalid expert projection geometry")
    formats = {1: "q4", 2: "q6_half"}
    for key, (sector, valid, padded, cols, rows, fmt) in entries.items():
        shape = roles.get((key >> 20) & 15)
        if shape is None:
            continue
        role = shape.role
        layer, expert, row = key >> 24, (key >> 12) & 255, key & 4095
        if (padded % 512 or row % shape.band_rows or row >= shape.output_rows
                or rows != min(shape.band_rows, shape.output_rows - row)
                or cols != shape.input_cols):
            raise ValueError("expert packet conflicts with model geometry")
        sectors = padded // 512
        band = Band(f"v8.l{layer}.e{expert}.{role}.r{row}", image, layer, expert,
                    role, row, sector * 512, sector_lba(sector, sectors), sectors, padded, valid)
        by_expert.setdefault((layer, expert), []).append(ExpertBand(band, rows, cols, formats[fmt]))
    order = [(shape.role, row) for shape in geometry
             for row in range(0, shape.output_rows, shape.band_rows)]
    rank = {key: i for i, key in enumerate(order)}
    for key, bands in by_expert.items():
        bands.sort(key=lambda record: rank[record.band.role, record.band.row])
        if [(record.band.role, record.band.row) for record in bands] != order:
            raise ValueError(f"incomplete expert packet geometry: {key}")
    return {key: tuple(bands) for key, bands in by_expert.items()}


def solve_wave(demand, routes, *, decision, layer, grants, price, carry=(),
               policy=Policy(), budget=Budget(), shared_bus=True, planner=None):
    """Schedule an already observed layer wave in the caller's actual issue order.

    demand is an ordered iterable of ExpertBand records from this image.
    routes maps absolute positions to rank-order expert IDs. price(operation,
    record, consumer) supplies Count quantities. For a subset replay the
    caller defines the boundary explicitly by supplying only that subset.
    An optional planner uses the joint residency plan_decision contract.
    """
    entry, fence, boundary = (f"{decision}.{name}" for name in ("entry", "route_observed", "done"))
    events = [Event(entry, "wave.entry", (), (), decision),
              Event(fence, "route.observed", (entry,), (), decision)]
    prices, requests, bindings = {}, [], {}
    previous = fence
    for record in demand:
        band = record.band
        if band.layer != layer:
            raise ValueError("band does not belong to the observed route layer")
        consumers = []
        for position, ranks in sorted(routes.items()):
            if len(ranks) != len(set(ranks)):
                raise ValueError("duplicate expert in the observed route")
            if band.expert not in ranks:
                continue
            consumer = {"position": position, "rank": ranks.index(band.expert)}
            event_id = f"{decision}.{band.id}.p{position}.use"
            events.append(Event(event_id, "expert.project", (previous,), ("rsp",), decision, event_id))
            prices[event_id] = price("project", record, consumer)
            bindings[event_id] = {**consumer, "band_id": band.id, "format": record.format,
                                  "rows": record.rows, "cols": record.cols}
            consumers.append(event_id)
            previous = event_id
        requests.append(Request(f"{decision}.{band.id}", band, fence, tuple(consumers),
                                price("sd", record, None), price("pi", record, None),
                                price("join", record, None)))
    events.append(Event(boundary, "wave.done", (previous,), (), decision))
    if planner is None:
        planner = plan_decision
    model = ModelWorkload(Graph(tuple(events), complete=True), prices, decision, bindings)
    result = planner(model.graph, model.event_prices, requests, grants,
                     entry=entry, boundary=boundary, decision=decision, known=(fence,),
                     carry=carry, policy=policy, budget=budget, shared_bus=shared_bus)
    return result, {**result.bindings, **model.bindings}


def bind_ordinary_band(group, packet, *, ordinal, image):
    """Bind a packet from the admitted ordinary schedule to its backing identity."""
    ordinal = packet.get("ordinal", ordinal)
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("invalid ordinary packet ordinal")
    layer = group.get("layer")
    if layer is None or (layer == -1 and group["role"] == "head"):
        layer = 0
    return Band(f"{group['id']}.{ordinal}", group.get("image", image),
                layer, group.get("expert"), group["role"],
                packet.get("row") or 0, packet["file_offset"], packet["lba"],
                packet["sectors"], packet["pi_bytes"], packet["valid_bytes"])


def solve_ordinary(groups, *, decision, image, grants, price, carry=(),
                   policy=Policy(), budget=Budget(), rdram_row_bytes=None):
    """Lower the supplied already-admitted packets in their consumer order.

    Each group supplies its backing identity, and each packet the verified file
    offset, LBA and extent. Dynamic requests must be resolved by the caller.
    Carry supplies original Resident records from the current boundary.
    Unrequested residents must be protected by caller-supplied grant exclusions.
    """
    entry, boundary = f"{decision}.entry", f"{decision}.done"
    events = [Event(entry, "wave.entry", (), (), decision)]
    prices, requests, bindings = {}, [], {}
    previous = entry
    for group in groups:
        for i, packet in enumerate(group["requests"]):
            role = group["role"]
            band = bind_ordinary_band(group, packet, ordinal=i, image=image)
            key = band.id
            skip = packet.get("skip", 0)
            if type(skip) is not int or not 0 <= skip <= band.pi_bytes-band.valid_bytes:
                raise ValueError("ordinary consumer slice exceeds PI landing")
            use = f"{decision}.{key}.use"
            resources = ("cpu",) if group["kind"] == "native" else ("rsp",)
            events.append(Event(use, role + ".use", (previous,), resources, decision, use))
            prices[use] = price("use", band)
            bindings[use] = dict(group=group["id"], ordinal=packet.get("ordinal", i), skip=skip,
                                 valid_bytes=band.valid_bytes)
            service = tuple(price(op, band) for op in ("sd", "pi", "join"))
            requests.append(Request(f"{decision}.{key}", band, entry, (use,), *service,
                                    after_previous_join=True))
            previous = use
    if not requests:
        raise ValueError("ordinary wave has no admitted requests")
    events.append(Event(boundary, "wave.done", (previous,), (), decision))
    model = ModelWorkload(Graph(tuple(events), complete=True), prices, decision, bindings)
    admitted = {request.band.id: request.band for request in requests}
    active_carry = []
    for resident in carry:
        band = admitted.get(resident.band.id)
        if band is not None:
            if resident.band != band:
                raise ValueError("ordinary carried backing changed")
            active_carry.append(resident)
            continue
        grant = grants[resident.space]
        size = resident.band.sd_bytes if resident.space == "cart" else resident.band.pi_bytes
        lo, hi = grant.bounds(resident.address, size)
        if resident.guarded_range is not None and resident.guarded_range != (lo, hi):
            raise ValueError("ordinary carried guards changed")
        if not any(a <= lo < hi <= b for a, b in grant.exclusions):
            raise ValueError("unrequested carried range requires a grant exclusion")
    carry = tuple(active_carry)
    args = dict(entry=entry, boundary=boundary, decision=decision, known=(entry,),
                carry=carry, policy=policy, budget=budget)
    inputs = (model.graph, model.event_prices, requests, grants)
    serial_fallback = False
    try:
        result = horizon_residency.plan_decision(*inputs, **args)
    except SearchIncomplete:
        result = horizon_residency.plan_serial_decision(*inputs, **args, refine=False)
        serial_fallback = True
    horizon_residency.verify_plan(result, grants, carry=carry)
    exported = ordinary_bindings(result, grants, bindings, rdram_row_bytes=rdram_row_bytes)
    return result, dict(exported, serial_fallback=serial_fallback)


def ordinary_bindings(result, grants, consumers, *, rdram_row_bytes=None):
    """Return actual bases and peak simultaneous transient RDRAM reservations."""
    if rdram_row_bytes is not None and (type(rdram_row_bytes) is not int or rdram_row_bytes <= 0):
        raise ValueError("RDRAM row size must be supplied by the hardware model")
    placements = {}
    for lease in result.reservations:
        grant = grants[lease.space]
        index, (start, _) = next((i, (a, b)) for i, (a, b) in enumerate(grant.windows)
                                 if a <= lease.range[0] < lease.range[1] <= b)
        addr, size = lease.address, lease.size
        info = dict(grant=index, offset=addr-start, address=addr, bytes=size, guarded=lease.range,
                    acquire=lease.acquire, ready=lease.ready, release=lease.release,
                    retained=lease.retained)
        if lease.space == "cart":
            info["sdram_tags"] = ((addr >> 11) & 0x7fff, ((addr+size-1) >> 11) & 0x7fff)
        else:
            info["dcache_index"] = memory_model.dcache_index(addr)
            if rdram_row_bytes is not None:
                phys = addr & 0x1fffffff
                info["rdram_rows"] = (phys//rdram_row_bytes, (phys+size-1)//rdram_row_bytes)
        placements[lease.id] = info
    live, bases = [], set()
    for lease in result.reservations:
        if lease.space == "rdram" and not lease.retained:
            bases.add(lease.address)
            start = result.witness[lease.acquire].start
            end = result.witness[lease.release].end
            if end > start:
                live.extend(((start, 1), (end, -1)))
    active = peak = 0
    for _, delta in sorted(live):
        active += delta
        peak = max(peak, active)
    return dict(landing_count=peak, landing_bases=sorted(bases),
                placements=placements, consumers=consumers,
                transfers=[dict(id=t.id, band=t.band.id, role=t.band.role, mode=t.mode,
                                lba=t.band.lba, file_offset=t.band.file_offset,
                                sd_sectors=t.band.sd_sectors, pi_bytes=t.band.pi_bytes,
                                cart=t.cart, ram=t.ram, events=dict(t.events))
                           for t in result.transfers])


def physical_resident_ledger(receipt, bands):
    """Join a physical resident receipt to the deployed expert band inventory.

    Export demand by identity, without inferring issue order from expert masks.
    Operator Count totals are observed prices for the recorded phase only.
    """
    if receipt["physical"] is not True:
        raise ValueError("resident ledger requires physical observations")
    phases = []
    for phase in receipt["phases"]:
        clocks = {}
        for name, row in phase["operators"].items():
            ticks = dict(outside=row["wall"] - row["reader"],
                         adapter=row["reader"] - row["rail"] - row["copy"],
                         controls=row["rail"] - row["sd"] - row["pi"],
                         copy=row["copy"], sd=row["sd"], pi=row["pi"])
            if min(ticks.values()) < 0:
                raise ValueError(f"operator Count partition failed: {name}")
            clocks[name] = dict(count=ticks, reads=row["reads"], pi_calls=row["chunks"],
                                pi_bytes=row["sectors"] * 512)
        if (sum(sum(row["count"].values()) for row in clocks.values()) != phase["ticks"]
                or sum(row["pi_bytes"] for row in clocks.values()) != phase["pi_bytes"]
                or sum(row["pi_calls"] for row in clocks.values()) != phase["calls"]):
            raise ValueError("resident phase accounting does not close")
        result = dict(phase=phase["i"], input=phase.get("input"), output=phase.get("output"),
                      wall_count=phase["ticks"], sd_calls=phase["sd_calls"], sd_bytes=phase["sd_bytes"],
                      pi_calls=phase["calls"], pi_bytes=phase["pi_bytes"],
                      rail_count=phase["rail"], operators=clocks)
        if phase["i"] >= 2:
            expert = phase["resident_expert"]
            demand = []
            for layer, (used, pins) in enumerate(zip(expert["used"], expert["pin"], strict=True)):
                for expert_id in range(used.bit_length()):
                    if used & (1 << expert_id):
                        hit = bool(pins & (1 << expert_id))
                        demand.extend(dict(id=b.band.id, role=b.band.role, offset=b.band.file_offset,
                                           lba=b.band.lba, padded=b.band.pi_bytes,
                                           valid=b.band.valid_bytes, format=b.format, resident=hit)
                                      for b in bands[layer, expert_id])
            hits = [row for row in demand if row["resident"]]
            misses = [row for row in demand if not row["resident"]]
            if (expert["fills"] or len(hits) != expert["hits"] or len(misses) != expert["bypass"]
                    or sum(row["padded"] for row in hits) != expert["hit_bytes"]
                    or sum(row["padded"] for row in misses) != expert["bypass_bytes"]):
                raise ValueError("deployed expert bands do not match physical traffic")
            result["expert_demand_unordered"] = demand
        phases.append(result)
    return dict(hz=receipt["hz"], ids=receipt["ids"], phases=phases,
                unknowns=["Later decode rank order and exact issue and release times",
                          "Dense and native per-call order and backing extents",
                          "Per-band Count, lane occupancy and grants for a new guest"])


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
