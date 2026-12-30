"""Join architecture packet layouts and observed consumers to Tick, before placement."""
from dataclasses import asdict, dataclass, replace
from typing import Mapping

from .event_ir import Event, Graph, Lease
from .graph_description import GraphDescription
from .inventory import Quantity
from .joint_residency import Band, CatalogSpan, Request
from .workload import ModelWorkload


GRAPH_ENTRY = "model.entry"
GRAPH_BOUNDARY = "model.boundary"


@dataclass(frozen=True)
class CallExecution:
    event: Event
    price: Quantity


@dataclass(frozen=True)
class RouteSelection:
    """An observed dispatch in an admitted slice, in the router's order."""

    router: str
    experts: tuple[int, ...]
    consumers: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class StructuralGraph:
    graph: Graph
    bindings: Mapping[str, dict]
    missing: Mapping[str, tuple[str, ...]]
    unresolved_dispatch: tuple[str, ...]


def describe_graph(description: GraphDescription, *, routes: tuple[RouteSelection, ...] = (),
                   routers: tuple[str, ...] = (), leases: tuple[Lease, ...] = ()) -> StructuralGraph:
    """Describe calibration work without constructing an executable workload.

    Adapters name routers whose dispatch they need. Only observed routes add
    consumer edges. Every operator still needs a linked kernel and a price.
    """
    graph, bindings, _ = _walk_graph(description, None, leases, routes)
    missing = {call.id: ("kernel", "price") for call in description.calls if call.role == "operator"}
    if len(set(routers)) != len(routers) or set(routers) - missing.keys():
        raise ValueError("unresolved dispatch must reference distinct operator calls")
    unresolved = tuple(key for key in routers if "dispatch" not in bindings[key])
    return StructuralGraph(graph, bindings, missing, unresolved)


def bind_graph(description: GraphDescription, identity: str, *,
               executions: Mapping[str, CallExecution], leases: tuple[Lease, ...] = (),
               routes: tuple[RouteSelection, ...] = ()) -> ModelWorkload:
    """Lower an admitted execution slice using explicit kernels and prices.

    Source nodes are ready at entry. The caller supplies an event per operator,
    state leases and any extra dependencies, plus runtime route observations for
    admitted expert calls. Input edges and route gates become dependencies. The
    native format's ports and slots remain in JSON-serializable event bindings.
    """
    if executions is None:
        raise ValueError("executions are required for a priced graph")
    graph, bindings, prices = _walk_graph(description, executions, leases, routes)
    return ModelWorkload(graph, prices, identity, bindings)


def _walk_graph(description, executions, leases, routes):
    calls = {call.id: call for call in description.calls}
    operators = {call.id for call in description.calls if call.role == "operator"}
    if calls.keys() & {GRAPH_ENTRY, GRAPH_BOUNDARY}:
        raise ValueError("call ID collides with model boundary")
    if executions is not None and executions.keys() != operators:
        raise ValueError(f"execution domain differs from operators: missing "
                         f"{sorted(operators - executions.keys())}, extra {sorted(executions.keys() - operators)}")

    dispatches = {}
    admitted = {}
    for route in routes:
        consumers = dict(route.consumers)
        if (route.router not in operators or route.router in dispatches or not route.experts
                or any(type(expert) is not int or expert < 0 for expert in route.experts)
                or len(set(route.experts)) != len(route.experts)
                or len(consumers) != len(route.consumers) or consumers.keys() - operators
                or route.router in consumers or any(type(expert) is not int for expert in consumers.values())
                or set(consumers.values()) != set(route.experts)):
            raise ValueError("invalid observed route or consumer")
        dispatches[route.router] = asdict(route)
        for consumer, expert in consumers.items():
            admitted.setdefault(consumer, []).append({
                "router": route.router, "expert": expert, "rank": route.experts.index(expert),
            })

    source = description.format
    outputs = description.call_outputs()
    values = {value.ref: value for value in description.values}
    events = [Event(GRAPH_ENTRY, "model.entry", (), (), source)]
    prices = {}
    bindings = {GRAPH_ENTRY: {"name": description.name, "format": source,
                              "opsets": dict(description.opsets),
                              "inputs": [asdict(endpoint) for endpoint in description.inputs]}}
    for call in description.calls:
        dependencies = tuple(use.value.call for use in call.inputs)
        selected = admitted.get(call.id, ())
        dependencies += tuple(item["router"] for item in selected)
        if executions is not None and call.id in executions:
            execution = executions[call.id]
            event, price = execution.event, execution.price
            if (event.id != call.id or event.service_ref is None
                    or not isinstance(price, Quantity) or price.unit != "cp0_tick" or price.value <= 0):
                raise ValueError(f"invalid or unpriced execution: {call.id}")
            dependencies += event.prerequisites
            prices[event.id] = price
        else:
            event = Event(call.id, call.operation, (), (), source)
        events.append(replace(event, prerequisites=tuple(dict.fromkeys(dependencies)) or (GRAPH_ENTRY,)))
        binding = dict(call=asdict(call), outputs=[asdict(value) for value in outputs[call.id]],
                       operands=[dict(slot=use.slot, **asdict(values[use.value])) for use in call.inputs])
        if call.id in dispatches:
            binding["dispatch"] = dispatches[call.id]
        if selected:
            binding["route_selections"] = selected
        bindings[call.id] = binding

    predecessors = {dependency for event in events for dependency in event.prerequisites}
    output_calls = tuple(endpoint.value.call for endpoint in description.outputs)
    terminals = tuple(event.id for event in events if event.id not in predecessors)
    finish = tuple(dict.fromkeys(output_calls + terminals))
    events.append(Event(GRAPH_BOUNDARY, "model.boundary", finish, (), source))
    bindings[GRAPH_BOUNDARY] = {"outputs": [asdict(endpoint) for endpoint in description.outputs]}
    complete = executions is not None
    omissions = () if complete else ("operator kernels and prices are not bound",)
    return Graph(tuple(events), leases, complete=complete, omissions=omissions), bindings, prices


@dataclass(frozen=True)
class Packet:
    key: str
    band: Band | CatalogSpan
    offset: int  # local byte offset inside the assembled object
    users: tuple
    known_after: str


def check_model(doc):
    dense = doc.get("routing") == "dense"
    if (doc["schema"] != "tick-model-v1" or
            type(doc["layers"]) is not int or doc["layers"] <= 0 or
            not all(type(doc[k]) is int for k in ("experts", "top_k")) or
            (dense and (doc["top_k"] or doc["experts"])) or
            (not dense and not 0 < doc["top_k"] <= doc["experts"]) or
            not all(isinstance(doc[k], str) and doc[k] for k in ("image", "architecture"))):
        raise ValueError("invalid model identity or dimensions")


def bind(doc, identity, graph, packets, *, prices, services, bindings=None):
    """One admitted operator slice. No routing, grant creation or price inference."""
    check_model(doc)
    if not isinstance(graph, Graph) or not graph.complete:
        raise ValueError("incomplete operator graph")
    events = {e.id for e in graph.events}
    meta = {k: dict(v) for k, v in (bindings or {}).items()}
    if meta.keys() - events:
        raise ValueError("binding outside operator graph")
    for binding in meta.values():
        if "model_inputs" in binding:
            binding["model_inputs"] = list(binding["model_inputs"])
    requests = []
    seen = set()
    for p in packets:
        b = p.band
        if (b.image != doc["image"] or p.key in seen or
                type(p.offset) is not int or p.offset < 0 or
                p.known_after not in events or not p.users or
                not set(p.users) <= events or len(set(p.users)) != len(p.users)):
            raise ValueError("invalid packet or unavailable consumer")
        if isinstance(b, Band) and (b.layer >= doc["layers"] or
                                    (b.expert is not None and b.expert >= doc["experts"])):
            raise ValueError("packet outside model")
        seen.add(p.key)
        sd, pi, join = services[p.key]
        if isinstance(b, CatalogSpan) != (sd is None):
            raise ValueError("service does not match backing")
        requests.append(Request(p.key, b, p.known_after, p.users, sd, pi, join))
        for user in p.users:
            binding = meta.setdefault(user, {})
            if isinstance(b, Band) and b.expert is not None and "route_selections" in binding:
                if not any((item["router"], item["expert"]) == (p.known_after, b.expert)
                           for item in binding["route_selections"]):
                    raise ValueError("packet expert or route gate differs from observed dispatch")
            binding.setdefault("model_inputs", []).append(dict(
                key=p.key, band=b.id, offset=p.offset, valid_bytes=b.valid_bytes,
                pi_bytes=b.pi_bytes, known_after=p.known_after))
    if not seen or seen != services.keys():
        raise ValueError("service domain differs from admitted packet set")
    return ModelWorkload(graph, prices, identity, meta), tuple(requests)


def layout(doc, packets, extent):
    """Validate the whole object before any offset is added to a live grant."""
    check_model(doc)
    cursor = 0
    for p in sorted(packets, key=lambda p: p.offset):
        b = p.band
        if p.offset != cursor or b.image != doc["image"]:
            raise ValueError("wrong backing, hole or alias in object layout")
        cursor += max(b.pi_bytes, b.sd_bytes)
    if not cursor or cursor != extent:
        raise ValueError("object size mismatch")

def retained_payload(wave, base, extent):
    """Constrain a subwave to packet offsets inside an already granted payload.

    The caller owns outer guards, admission, and publication of the complete object.
    Each packet gets an independently held payload window in physical order.
    """
    from dataclasses import replace
    from .joint_residency import Grant, Policy
    outer = wave.grants["cart"]
    if not outer.permits(base, extent):
        raise ValueError("object exceeds grant")
    windows, addresses = [], []
    for r in wave.requests:
        band = r.band
        if not isinstance(band, Band):
            raise ValueError("requires mutable storage")
        offsets = set()
        for user in r.consumers:
            item, = (p for p in wave.model.bindings[user]["model_inputs"] if p["key"] == r.id)
            if (item["band"], item["pi_bytes"], item["valid_bytes"], item["known_after"]) != (
                    band.id, band.pi_bytes, band.valid_bytes, r.known_after):
                raise ValueError("stale model binding")
            offsets.add(item["offset"])
        offset, = offsets
        addr = base + offset
        if offset < 0 or addr % outer.align or offset + band.sd_bytes > extent:
            raise ValueError("packet outside payload")
        windows.append((addr, addr + band.sd_bytes))
        addresses.append(("cart", band.id, addr))
    keys = tuple(k for _, k, _ in addresses)
    policy = Policy(mode="fixed", keep=tuple(("cart", k) for k in keys),
                    fixed_addresses=tuple(addresses), groups=(keys,))
    grant = Grant(tuple(sorted(windows)), align=outer.align, guard_before=0, guard_after=0)
    return replace(wave, policy=policy, grants={**wave.grants, "cart":grant})


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
