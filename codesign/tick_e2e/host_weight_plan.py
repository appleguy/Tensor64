"""Bind observed CPU tensor consumers to the existing Tick residency planner.

The reference execution admits one decision at a time. The source addresses
and service prices describe a host fixture, with no console memory budget.
"""
from collections import defaultdict
from math import prod

from . import joint_residency as residency, layer_serial, window_pack
from .event_ir import Event, Lease
from .graph_description import Call, Endpoint, GraphDescription, InputUse, ValueRef, ValueSpec
from .inventory import Quantity
from .model_description import (GRAPH_BOUNDARY, GRAPH_ENTRY, CallExecution,
                                Packet, bind, bind_graph)


def event_id(index):
    return f"call.{index}"


def _state_window(visit):
    """Validate the native cache geometry carried over the host planning boundary."""
    if not isinstance(visit, dict):
        raise ValueError("invalid native attention state")
    key, value, lag = (visit.get(name) for name in ("key_shape", "value_shape", "lag_shape"))
    shapes = [(key, 3), (value, 3)]
    if "lag_shape" in visit:
        if not visit.get("lag_dtype"):
            raise ValueError("missing native attention lag dtype")
        shapes.append((lag, 2))
    elif "lag_dtype" in visit or "lag_capacity" in visit:
        raise ValueError("missing native attention lag shape")
    for shape, minimum_rank in shapes:
        if (not isinstance(shape, (tuple, list)) or len(shape) < minimum_rank
                or any(type(axis) is not int or axis <= 0 for axis in shape)):
            raise ValueError("invalid native attention state shape")
    before = visit.get("positions_before")
    after = key[-2]
    if type(before) is not int or not 0 <= before < after:
        raise ValueError("native attention state must append to its KV history")
    lag_capacity = visit.get("lag_capacity", 2)
    if tuple(key) != tuple(value) or (lag is not None and (
            type(lag_capacity) is not int or lag_capacity < 1 or
            lag[0] != key[0] or lag[1] != min(after, lag_capacity))):
        raise ValueError("native attention KV and lag extents disagree")
    return before, after


def _place_state(state, window, capacity, base):
    """Reserve the persistent prefix independently of the current routed weights."""
    if not window or type(capacity) is not int or capacity < window[1]:
        raise ValueError("attention history exceeds state capacity")
    widths = {"torch.float16": 2, "torch.bfloat16": 2, "torch.float32": 4, "torch.float64": 8}
    objects, views = [], []
    limit = base
    for visit, item in enumerate(state):
        group = []
        roles = [("key", -2), ("value", -2)]
        if "lag_shape" in item:
            roles.append(("lag", 1))
        for role, axis in roles:
            shape = list(item[role + "_shape"])
            shape[axis] = min(capacity, item.get("lag_capacity", 2)) if role == "lag" else capacity
            dtype = item["lag_dtype" if role == "lag" else "kv_dtype"]
            if dtype not in widths:
                raise ValueError("unknown host cache dtype")
            size = prod(shape) * widths[dtype]
            key = f"native_state.{visit}.{role}"
            objects.append(dict(id=key, size=size, alignment=64, guard_before=0, guard_after=0))
            group.append(dict(id=key, shape=shape, dtype=dtype, bytes=size, axis=axis))
            limit += (size + 63) // 64 * 64
        views.append(group)
    addresses = window_pack.pack(objects, [dict(id="cache", start=base, end=limit)], [])
    for group in views:
        for view in group:
            view["address"] = addresses[view["id"]]
    return dict(start=base, end=limit, visits=views, before=window[0], after=window[1])


def plan_weights(image, calls, weights, *, routed, ram_base=0, state=None, geometry=None,
                 state_capacity=None):
    """Return verified load and use addresses for one observed forward.

    Calls contain the actual ordered ATen operations and stable backing owners.
    Weight owners are deduplicated by the caller, including tied embeddings.
    """
    users = defaultdict(list)
    for index, call in enumerate(calls):
        for name in call["weights"]:
            users[name].append(event_id(index))
    if not users or not users.keys() <= weights.keys():
        raise ValueError("missing weight consumers or backing")
    sources = {name: "parameter:" + name for name in users}
    logical = [Call(key, "parameter", name, role="initializer")
               for name, key in sources.items()]
    specs = [ValueSpec(ValueRef(key), name, tuple(weights[name]["shape"]), weights[name]["dtype"])
             for name, key in sources.items()]
    operations = {}
    before = GRAPH_ENTRY
    visits = 0
    window = None
    leases = []
    for index, call in enumerate(calls):
        event = event_id(index)
        values = tuple(InputUse(ValueRef(sources[name]), ("parameter", position))
                       for position, name in enumerate(call["weights"]))
        attributes = {k: v for k, v in call.items() if k not in {"weights", "operation", "visit"}}
        visit = call.get("visit")
        reads = writes = ()
        if state is not None and "attention" in call["operation"]:
            if visits >= len(state) or (visit is not None and visit != visits):
                raise ValueError("native attention execution changed visit order")
            visit = visits
            visits += 1
            visit_state = state[visit]
            observed_window = _state_window(visit_state)
            if window is None:
                window = observed_window
            elif window != observed_window:
                raise ValueError("native attention visits disagree on the decision window")
            attributes["native_state"] = visit_state
            region = f"native_state.{visit}"
            lease = Lease(region, 0, GRAPH_ENTRY, GRAPH_BOUNDARY)
            leases.append(lease)
            if visit_state["positions_before"]:
                reads = (region + "@0",)
            writes = (region + "@0",)
        logical.append(Call(event, call["operation"], event, values, visit=visit,
                            attributes=attributes))
        specs.append(ValueSpec(ValueRef(event)))
        runtime = Event(event, call["operation"], (before,), ("cpu",), image, event,
                        reads=reads, writes=writes)
        operations[event] = CallExecution(
            runtime, Quantity(1, "cp0_tick", "model", "host logical operation"))
        before = event
    if state is not None and len(state) != visits:
        raise ValueError("native state and attention calls disagree")
    description = GraphDescription(image, "pytorch", tuple(logical), tuple(specs), (),
                                   (Endpoint("forward", ValueRef(before)),),
                                   {name: weights[name] for name in users})
    program = bind_graph(description, "host", executions=operations, leases=tuple(leases))

    cart_end = 0
    packets, carry, service = [], [], {}
    for name, consumers in users.items():
        size = weights[name]["bytes"]
        address = cart_end
        cart_end += (size + 63) // 64 * 64
        band = residency.CatalogSpan(name, image, "host_tensor", size, address)
        carry.append(residency.Resident("cart", band, address, "source:" + name, image))
        key = f"weight.{len(packets)}"
        packets.append(Packet(key, band, 0, tuple(consumers), GRAPH_ENTRY))
        service[key] = (None, Quantity(max(1, (size + 511)//512), "cp0_tick",
                                       "model", "host logical transfer"), None)
    doc = dict(schema="tick-model-v1", architecture=image, image=image,
               routing="routed" if routed else "dense",
               **(geometry or dict(layers=1, experts=0, top_k=0)))
    model, requests = bind(doc, program.identity, program.graph, packets,
                           prices=program.event_prices, services=service, bindings=program.bindings)
    layout = None
    if state_capacity is not None:
        layout = _place_state(state, window, state_capacity, ram_base)
        layout["image"] = image
    weight_base = layout["end"] if layout else ram_base
    grants = {
        "cart": residency.Grant(((0, cart_end),), align=64, guard_before=0, guard_after=0),
        "rdram": residency.Grant(((weight_base, weight_base + cart_end),), align=64,
                                 guard_before=0, guard_after=0),
    }
    policy = residency.Policy(mode="fixed", keep=tuple((space, name) for space in grants for name in users))
    result = layer_serial.seeded_decision(
        model.graph, model.event_prices, requests, grants, entry=GRAPH_ENTRY, boundary=GRAPH_BOUNDARY,
        decision=model.identity, known={GRAPH_ENTRY}, carry=carry, policy=policy,
        refine=False, overlapping_consumers=True,
    )
    slots = {slot.id: slot for slot in result.reservations}
    operations = [{} for _ in calls]
    loads = []
    for transfer in result.transfers:
        slot = slots[transfer.ram]
        load = {"address": slot.address, "bytes": slot.size, "lease": slot.id}
        issue = result.witness[transfer.events["pi_issue"]].start
        ready = result.witness[slot.ready].end
        loads.append((issue, ready, transfer.band.id, load))
        for index, user in enumerate(transfer.consumers):
            call_index = int(user.removeprefix("call."))
            operations[call_index][transfer.band.id] = {
                **load,
                "last_use": index == len(transfer.consumers)-1,
            }
    scheduled = [[] for _ in calls]
    next_call = 0
    for _, ready, name, load in sorted(loads):
        while next_call < len(calls) and result.witness[event_id(next_call)].start < ready:
            next_call += 1
        if next_call == len(calls):
            raise ValueError("landing completed after the last operation")
        scheduled[next_call].append([name, load])
    return dict(operations=operations, scheduled=scheduled, arena_bytes=weight_base + cart_end,
                state_layout=layout,
                pi_bytes=result.traffic.pi_bytes, transfers=len(result.transfers),
                model_ticks=result.result.makespan,
                planner_status=result.result.status, ram_base=ram_base, state_leases=len(leases))
