"""Bind admitted V8 expert consumers to the architecture-neutral Tick planner."""
from dataclasses import dataclass

from ..tick_e2e.event_ir import Event, Graph
from ..tick_e2e.joint_residency import Band, Budget, Policy, Request, plan_decision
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
