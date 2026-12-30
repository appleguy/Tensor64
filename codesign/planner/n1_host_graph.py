"""N1 call identity and observed route binding for shared graph ingestion."""
from collections import defaultdict

from codesign.tick_e2e import graph_description as gd, model_description as md
from codesign.tick_e2e.event_ir import Event, Lease
from codesign.tick_e2e.inventory import Quantity


def marker(value):
    return Quantity(value, "cp0_tick", "model", "ordinal host test service")


def read_workload(identity, operation, *, extent=None, score_count=0):
    """Synchronous read slice with a host consumer at the API boundary."""
    source, use = gd.ValueRef("known"), gd.ValueRef("use")
    calls = (
        gd.Call("known", "catalog_known", operation, role="initializer", attributes=extent or {}),
        gd.Call("use", "host_read", operation, (gd.InputUse(source, ("bytes",)),)),
    )
    values = (gd.ValueSpec(source), gd.ValueSpec(use))
    output = gd.Endpoint("payload", use)
    executions = {"use": md.CallExecution(
        Event("use", "host_read", (), ("cpu",), identity, "use"), marker(1))}
    if type(score_count) is not int or score_count < 0:
        raise ValueError("invalid N1 FP32 score count")
    if score_count:
        scores = gd.ValueRef("logits.publish")
        calls += (gd.Call(scores.call, "head_logits", operation,
                          (gd.InputUse(use, ("head_bytes",)),)),)
        values += (gd.ValueSpec(scores, shape=(score_count,), dtype="float32"),)
        output = gd.Endpoint("logits", scores)
        executions[scores.call] = md.CallExecution(
            Event(scores.call, "head_logits", (), ("cpu",), identity, scores.call,
                  number_format="f32"), marker(1))
    description = gd.GraphDescription(identity, "n1-host-read", calls, values, (), (output,))
    return md.bind_graph(description, identity, executions=executions)


def observed(identity, trace, read_calls, routes, layers):
    """Bind ordered calls, repeated ownership, cache state and admitted routes."""
    calls, values, inputs, outputs = [], [], [], []
    executions, routers = {}, {}
    consumers, kv = defaultdict(list), {}
    token_refs = {}
    previous = None
    reads = iter(read_calls)
    for i, row in enumerate(trace):
        kind, p, *fields = row.split(",")
        p = int(p)
        call_id = f"p{p}.call{i}"
        visit = None
        attrs, uses, reads_state, writes_state = {}, [], (), ()
        if kind == "Y":
            continue
        if p not in token_refs:
            token = gd.ValueRef(f"token{p}")
            token_refs[p] = token
            calls.append(gd.Call(token.call, "token_id", "token", role="input"))
            values.append(gd.ValueSpec(token, shape=(), dtype="int32"))
            inputs.append(gd.Endpoint(token.call, token))
        if previous is not None:
            uses.append(gd.InputUse(previous, ("sequence",)))
        if kind == "C":
            pos, site, src, size, name = next(reads)
            assert pos == p
            attrs.update(source=src, bytes=size)
            if name is None:
                visit = site
                rank = len(consumers[p, visit])
                expert = routes[p][visit][rank]
                consumers[p, visit].append((call_id, expert))
                owner = f"core.{visit%layers}.expert.{expert}"
                operation = "expert_weights"
            else:
                visit = site if 0 <= site < len(routes[p]) else None
                owner = name.rpartition(".")[0] or name
                operation = "cart_weights"
                if site == 99 and name.startswith("head.") and size < 1024:
                    operation = "tied_embedding"
                    uses.append(gd.InputUse(token_refs[p], ("token",)))
        elif kind == "R":
            row_id, src, size = map(int, fields)
            attrs.update(row=row_id, source=src, bytes=size)
            owner, operation = "engram.table", "indexed_row"
            uses.append(gd.InputUse(token_refs[p], ("token",)))
        elif kind == "X":
            site, operation, _ = fields
            site = int(site)
            visit = site if 0 <= site < len(routes[p]) else None
            owner = f"core.{site%layers}.{operation}" if visit is not None else f"site.{site}.{operation}"
            if operation == "route.ids":
                routers[p, site] = call_id
            if operation == "av":
                state = f"kv.site.{site}"
                kv.setdefault(state, call_id)
                reads_state = (state + "@0",) if p else ()
                writes_state = (state + "@0",)
        elif kind == "T":
            owner, operation = "head", "logits"
        else:
            raise ValueError(f"unknown capture row {kind}")
        call = gd.Call(call_id, operation, owner, tuple(uses), visit, attributes=attrs)
        value = gd.ValueRef(call_id)
        values.append(gd.ValueSpec(value, shape=(2048,), dtype="float32") if kind == "T"
                      else gd.ValueSpec(value))
        if kind == "T":
            outputs.append(gd.Endpoint(f"logits{p}", value))
        calls.append(call)
        executions[call_id] = md.CallExecution(Event(
            call_id, operation, (), ("cpu",), identity, call_id,
            reads=reads_state, writes=writes_state,
            number_format="f32" if kind == "T" else None), marker(1))
        previous = value
    assert next(reads, None) is None
    assert routers.keys() == consumers.keys()
    dispatches = tuple(md.RouteSelection(routers[p, v], tuple(routes[p][v]), tuple(members))
                       for (p, v), members in consumers.items())
    leases = tuple(Lease(key, 0, acquire, md.GRAPH_BOUNDARY) for key, acquire in kv.items())
    description = gd.GraphDescription(identity, "n1-host-trace", tuple(calls),
                                      tuple(values), tuple(inputs), tuple(outputs))
    return md.bind_graph(description, identity, executions=executions, leases=leases,
                         routes=dispatches)
