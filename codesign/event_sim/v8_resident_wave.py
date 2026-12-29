"""Bind admitted V8 expert consumers to the architecture-neutral Tick planner."""
from dataclasses import dataclass

from ..tick_e2e.event_ir import Event, Graph
from ..tick_e2e.joint_residency import Band, Budget, Policy, Request, plan_decision


@dataclass(frozen=True)
class ExpertBand:
    band: Band
    rows: int
    cols: int
    format: str


def bind_expert_bands(entries, *, image, sector_lba):
    """Adapt deployed lookup entries using a caller-verified FAT extent map.

    sector_lba(first_sector, count) resolves an entire contiguous backing span
    and must reject missing or fragmented coverage for that span.
    """
    by_expert = {}
    roles = {5: "gate", 6: "up", 7: "down"}
    formats = {1: "q4", 2: "q6_half"}
    for key, (sector, valid, padded, cols, rows, fmt) in entries.items():
        role = roles.get((key >> 20) & 15)
        if role is None:
            continue
        layer, expert, row = key >> 24, (key >> 12) & 255, key & 4095
        if padded % 512 or rows != 64 or cols != (512 if role == "down" else 768):
            raise ValueError("unexpected deployed expert packet shape")
        sectors = padded // 512
        band = Band(f"v8.l{layer}.e{expert}.{role}.r{row}", image, layer, expert,
                    role, row, sector * 512, sector_lba(sector, sectors), sectors, padded, valid)
        by_expert.setdefault((layer, expert), []).append(ExpertBand(band, rows, cols, formats[fmt]))
    order = [("gate", row) for row in range(0, 512, 64)]
    order += [("up", row) for row in range(0, 512, 64)]
    order += [("down", row) for row in range(0, 768, 64)]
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
    result = planner(Graph(tuple(events), complete=True), prices, requests, grants,
                     entry=entry, boundary=boundary, decision=decision, known=(fence,),
                     carry=carry, policy=policy, budget=budget, shared_bus=shared_bus)
    return result, {**result.bindings, **bindings}


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
