"""Fixed warm V6 projection for offline replay of an admitted position."""
import json
from itertools import groupby
import linked_pages_v8 as pages
from pathlib import Path
from dataclasses import replace
from codesign.tick_e2e import joint_horizon, joint_ring, whole_policy, whole_token
from codesign.tick_e2e.inventory import Quantity
from token_complete import Complete
from token_inputs import TokenInputs
from token_mixed import calibrated, price


def _payload(t, plan, tx, visits, catalog):
    """Addresses are CPU KSEG0, SP offsets include the IMEM bit."""
    b = tx.band
    role = b.role
    if role == "down":
        role = "down_q4" if t.doc["expert_layers"][b.layer]["group"] == "Q4" else "down_q6"
    ram, = (r.address for r in plan.reservations if r.id == tx.ram)
    shape, = (x for x in t.shapes.values()
              if (x["valid"], x["backing"]) == (b.valid_bytes, b.pi_bytes))
    rows = []
    for v in visits:
        k = v["id"]
        if v["role"] != role or t.back[k] != v["backing"]:
            raise ValueError("visit does not match linked packet")
        page = catalog[k]
        width = 832 if k == "head" else (512 if b.role == "down" else 768)
        spans = pages.dmem(k, width)
        code = (t.back[k], 4096 + page["address"], page["size"]) if v["load"] else None
        const = tiles = None
        if v["constants"]:
            symbol = "q4_constants" if k in ("q4", "q4s") else "q6_constants"
            const = (t.nm[symbol][0], spans["constants"][0], v["constants"])
        if v["op"] == "project":
            n = spans["weight"][1] - spans["weight"][0]
            tiles = tuple((ram + i * shape["stride"], n) for i in range(shape["tiles"]))
            if any(src + size != ram + offset for (src, size), (offset, _) in
                   zip(tiles, shape["cpu_reads"], strict=True)):
                raise ValueError("weight tile reaches CPU trailer")
        rows.append(dict(page=k, op=v["op"], dmem=spans, code=code, constants=const,
                         weight_tiles=tiles, activation_source=None, return_destination=None))
    return dict(visits=tuple(rows), dma_ticks=None, timing="inclusive")


def project(config, bundle, *, advance=(), on_wave=None, use_handoffs=True):
    def read(path):
        return json.loads(path.read_text())
    spec = read(config)
    timed, lane = (config.parent/spec[k] for k in ("timed", "lane"))
    document = read(bundle)
    files = document["inputs"]
    policy = read(bundle.parent/files["placement"])
    decision = read(bundle.parent/files["mixed-issue-plan"])
    search = read(bundle.parent/"search.json")
    session = read(bundle.parent/files["session-plan"])
    program = read(bundle.parent/files["imem-plan"])
    if session["image"] != decision["image"] or session["selected"]["switch"] != "drained":
        raise ValueError("unknown controller transition")
    strip = program.get("strip_backing", "stock")
    catalog = {p["id"]: p for p in program["pages"]}
    visits = iter((k, tuple(rows)) for k, rows in groupby(program["visits"], lambda v: v["request"]))
    sp_dma = {}
    layout = tuple(map(tuple, decision["layout"]))
    binding = bundle.parent/document["binding"] if "binding" in document else config.parent/spec["binding"]
    inp = TokenInputs.deployed(timed, lane, offsets=None, binding=binding)
    t = Complete(timed, lane, Path(decision["linked"]), inputs=inp, strip=strip)
    if (t.doc["image"] != decision["image"] or t.route[0]["position"] != search["position"]
            or layout not in [x[1] for x in t.spec.layouts]):
        raise ValueError("wrong workload or unlinked layout")
    t.layout = layout
    placed = policy["placement"]
    original = read(inp.placement)
    if (placed["packed_image"] != t.doc["image"] or placed["layers"] != original["layers"]
            or [x["payload"] for x in placed["slots"]] != [x["payload"] for x in original["slots"]]):
        raise ValueError("historical prompt does not establish selected owners")
    clocks = calibrated(timed)[1]
    groups = {g["id"]: g for g in policy["groups"]}
    schedule = read(bundle.parent/files["whole-schedule"])
    rolling = schedule.get("rolling_pages")
    if rolling is not None:
        from cart_pages_v6 import page_spans, placement, bind_wave
        plan = placement(bundle.parent/files["placement"], description=inp.description)
        windows = page_spans(plan,rolling,schedule.get("rolling_domain"))
        for key,g in groups.items():
            if key.endswith(".bypass") and any(
                    g["requests"][i]["cart"] != rolling[page]
                    for i,op,page,_ in g["actions"] if op == "USE"):
                raise ValueError("template and rolling page disagree")
    streams, after, admission = [], {}, {}
    native_rows = iter((g, i, r) for node in policy["sequence"] if "call" in node
                       for g in (groups[node["call"]],) if g["kind"] == "native"
                       for i, r in enumerate(g["requests"]))
    pending = ()
    first = 0
    for step in t.compose_all():
        w = step.wave
        name = w.model.identity
        b = w.requests[0].band
        owner = None
        native = bool(step.fixed_home)
        if native:
            # The older Complete adapter labels a bounce copy as project_and_fold.
            use, = w.requests[0].consumers
            events = tuple(replace(e, operation="bounce_copy", resources=("cpu",))
                           if e.id == use else e for e in w.model.graph.events)
            w = replace(w, model=replace(w.model, graph=replace(w.model.graph, events=events)))
            if b.role == "router" and step.after:
                admission[b.layer] = name
        else:
            expert = b.role in ("gate", "up", "down")
            if expert:
                owner = admission[b.layer]
                mode = "bypass" if w.ring else b.role
                group = groups[f"experts.{b.layer}.{mode}"]
            else:
                group = groups[f"dense.{b.role}.{max(0,b.layer)}"]
            w = price(w, t.doc["expert_layers"][b.layer]["group"] if expert else None, clocks)
            if w.ring:
                w = replace(w, ring=replace(w.ring, managed=True, close=False, first=first,
                                            depth=session["selected"]["credits"]))
                if rolling is not None:
                    w = bind_wave(w, windows)
                first += len(w.requests)
        if on_wave is not None:
            on_wave(name, w)
        def collect(plan):
            if native:
                output = w.model.bindings[use]["fixed_output"]
                bindings = {**plan.bindings, use:{**plan.bindings.get(use,{}), "fixed_output":output}}
                plan = replace(plan, bindings=bindings)
            streams.append((name, plan, owner))
        mask = joint_ring.advanced_ordinals(group["actions"]) if w.ring else None
        selected, actions = whole_policy.solve_wave(w, early_mask=mask, collector=collect)
        if native:
            group, ordinal, req = next(native_rows)
            expected = [[0, *row[1:]] for row in group["actions"] if row[0] == ordinal]
            if (actions != expected or group["role"] != b.role or req["valid_bytes"] != b.valid_bytes
                    or (b.role != "embed" and (req["lba"], req["pi_bytes"]) != (b.lba, b.pi_bytes))):
                raise ValueError("different native chunk " + name)
        if not native and actions != group["actions"]:
            raise ValueError("different selected actions for " + name)
        if not native:
            for tx in selected.transfers:
                index, calls = next(visits)
                if index != len(sp_dma):
                    raise ValueError("incomplete visit stream")
                use, = tx.consumers
                key = f"{len(streams)-1}/{use}"
                sp_dma[key] = _payload(t, selected, tx, calls, catalog)
        # Keep horizon output handoffs distinct from packet RELEASE.
        pending = joint_horizon._carry(step, w, selected, pending, ())
        for f in step.after:
            live = {x.key: x for x in pending}
            for key in f.finish:
                if live.pop(key).users != (f.name,):
                    raise ValueError("fence cannot retire outstanding users")
            pending = (*live.values(), *f.publish)
        after[name] = [(f.name, Quantity(f.duration, "cp0_tick", "aggregate_proration",
                        "native after-copy operator") if native else None) for f in step.after]
    if pending or next(native_rows, None) is not None:
        raise ValueError("missing final user or native chunk")
    if next(visits, None) is not None:
        raise ValueError("unused visits")
    base = whole_token.join(streams, after=after, advance=advance, sp_dma=sp_dma)
    if not use_handoffs:
        return base
    if "matrix_handoffs" not in schedule:
        return base
    if advance:
        raise ValueError("cannot mix manual cuts and a compiled handoff schedule")
    from codesign.tick_e2e import resident_handoff
    from resident_cuts_v6 import opportunities, validate
    dense = read(bundle.parent/files["token-waves"])
    wanted = validate(dense, schedule["matrix_handoffs"])
    names = opportunities(base, dense)
    active = [name for name, row in names.items() if row in wanted]
    if len(active) != len(wanted):
        raise ValueError("compiled handoff is missing from the bound token")
    return resident_handoff.bind(base, names, active=active)[0]


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
