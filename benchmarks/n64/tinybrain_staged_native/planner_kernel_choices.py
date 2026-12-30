"""Finalize mixed-v6 implementation choices on the *issued* schedule and sized link.

Inputs are prequalified offers, never inferred from an archive name or an NM
address. The guest independently rebinds the chosen implementations after link.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import joint_router_v6 as router
import v_kernel_choice as value
from joint_decision_v8 import Memory, plan_read_only_arena
from joint_precision_v8 import symbols
from linked_pages_v8 import value_choice
from router_choice_v6 import default_workload, select_router
from token_v6 import replay_dense


def _read(path):
    return json.loads(Path(path).read_text())


def _workload(opts, split):
    from joint_workload_v6 import load
    w = (load(opts["workload"], active_demand=split.get("active_demand", False))
         if opts.get("workload") else default_workload())
    if (opts["prompt"], opts["steps"]) != (len(w.prompt), w.cap):
        raise ValueError("kernel prices need the bound workload")
    return w


def _fold_interval(grant, linked, occupied):
    # The grant comes from the caller or the prior admitted memory plan.
    # The map can disqualify a reservation but never create one.
    if not grant:
        return None
    table = None
    for line in linked.splitlines():
        fields = line.split()
        if len(fields)!=4:
            continue
        address, size, kind, name = fields
        a, n = int(address,16), int(size,16)
        if name=="tb_pk_value_parts" and kind.lower()=="r" and n==1024:
            table = [a,a+n]
        elif n and 0x80000000<=a<a+n<=0x80800000:
            occupied.append([a,a+n])
    if table!=grant:
        return None
    try:
        plan_read_only_arena({},arena=grant,occupied=occupied)
    except ValueError:
        return None
    return table


def _value(opts, program, description, split, cold_path, waves, workload, occupied, linked):
    """Preserve an admissible incumbent when this workload or split is unpriced.

    v_evidence carries evidence as in joint_value_plan.linked_inputs, occupied
    intervals and schedule paths relative to that document. Only the RDRAM
    landing is relocated. All candidates must load against this cold catalog.
    """
    stock = dict(program, v_kernel=value.STOCK)
    stock.pop("v_fold_table", None)

    def keep(reason):
        if incumbent is stock:
            reason = "invalid fold reservation, stock requires ordinary relink: " + reason
        return incumbent, split, dict(reason=reason, schedule="producer")

    policy = opts.get("v_policy", "selected")
    if policy not in ("stock", "selected"):
        raise ValueError("unknown V policy")
    if policy == "stock":
        return stock, split, dict(reason="stock control", schedule="producer")
    prior = waves["memory"].get("read_only_arena")
    arena = _fold_interval(opts.get("v_arena", prior), linked, occupied)
    current = value_choice(program)
    incumbent = dict(program, v_kernel=current)
    if current==value.FOLD and not (arena and arena==prior==program.get("v_fold_table")):
        incumbent = stock
    missing = [key for key in ("v_prices","v_evidence") if not opts.get(key)]
    if missing:
        return keep("missing " + ", ".join(missing))
    baseline = default_workload()
    if (workload.prompt, workload.cap) != (baseline.prompt, baseline.cap):
        return keep("no matching workload calibration")
    source = Path(opts["v_evidence"])
    bound = _read(source)
    evidence = bound["evidence"]
    if evidence.get(value.STOCK, {}).get("linked_zhash") != value.DIGESTS[value.STOCK] or (
            evidence[value.STOCK].get("ordered") is not True):
        return keep("missing ordered stock evidence")
    excluded = list(occupied)
    if not bound.get("occupied"):
        arena = None
    else:
        excluded.extend(bound["occupied"])
    token = SimpleNamespace(layout=tuple(map(tuple, waves["layout"])),
                            waves=[SimpleNamespace(**row) for row in waves["waves"]])

    class BoundSplit:
        def __init__(self, path):
            self.doc = dict(_read(path), landing=split["landing"])

        def read_text(self):
            return json.dumps(self.doc)

    offers = {}
    unavailable = {}
    if bound["schedules"].keys() - value.SCHEDULES:
        raise ValueError("unknown schedule in binding")
    for name in sorted(value.SCHEDULES):
        path = bound["schedules"].get(name)
        if not path:
            unavailable[name] = "no schedule offered"
            continue
        try:
            offers[name] = BoundSplit(source.parent / path)
        except FileNotFoundError:
            unavailable[name] = "schedule file missing"
    matches = [name for name, candidate in offers.items() if candidate.doc == split]
    if len(matches) != 1:
        selected, original, info = keep("producer split does not identify a unique offered schedule")
        return selected, original, dict(info, rejected=unavailable)
    name, = matches
    # A disjoint fold reservation is always explicit and may be declined.
    prices = _read(opts["v_prices"])
    priced = {(x["value_kernel"],x["schedule"]) for x in prices["fitted"]["candidates"]}
    selected, pair, audit, candidate, _ = value.produce(
        incumbent, description, prices, (incumbent["v_kernel"], name), evidence, offers,
        cold_path, token, fold_table=arena, rdram_grant=arena, occupied=excluded)
    selected["v_kernel"] = pair[0]
    reason = audit["incumbent_status"]
    unavailable.update(audit["rejected_schedules"])
    for variant in value.DIGESTS:
        for schedule in sorted(offers.keys()-unavailable.keys()):
            row = audit.get((variant,schedule))
            if row is None or row["total_ticks"] is None:
                if (variant,schedule) not in priced or row is not None:
                    why = "missing or incomplete price"
                elif variant==value.FOLD:
                    why = "missing fold evidence or inadmissible reservation"
                else:
                    why = "missing ordered link evidence"
                unavailable[variant+"/"+schedule] = why
    if audit[pair]["total_ticks"] is None:
        reason = "unpriced incumbent retained"
    if incumbent is stock:
        reason = "invalid fold reservation, " + pair[0] + " requires ordinary relink"
    return selected, candidate.doc, dict(schedule=pair[1], reason=reason,
        price=audit[pair], rejected=unavailable, basis="modeled inclusive V + exposed SD")


def _prep(opts, split, cold, waves, program, description, linked, whole, router_shell):
    policy = opts.get("ap_policy", "selected")
    prices = opts.get("ap_prices")
    if not router_shell:
        return None, "router reader unavailable"
    if whole.get("matrix_handoffs"):
        return None, "matrix handoffs active"
    if len(whole.get("rolling_pages", ())) != 4:
        return None, "requires four rolling credits"
    if not prices and policy != "scout":
        return None, "missing activation prices"
    args = split, cold, waves, program, description
    shape = dict(prompt=opts["prompt"], steps=opts["steps"])
    sys.path.insert(0, str(router.KERNEL))
    try:
        import activation_plan as ap
        if policy == "scout":
            result = ap.scout(*args, **shape)
        else:
            result = ap.select_actions(*args, linked, _read(prices), policy=policy, **shape)
    finally:
        sys.path.pop(0)
    return result, result["reason"]


def _router_landing(scout, position, memory, grant):
    """Only the alias can move at relink. Never relocate the arena or grant."""
    if not grant or memory.count != 2 or not {"jp_landing_arena","hp_second"} <= scout.keys():
        return None
    if scout["jp_landing_arena"] != position.arena:
        raise ValueError("router precision arena differs from sized link")
    return position.landing


def _warm_router(offer, *, workload, description, whole, linked, memory, sizing):
    """Bind the decode-only native view. Its buffer reuses A after the O join."""
    from joint_warm_router import bind, NATIVE_LBA, PADDED
    from joint_whole_schedule import native_source, SECTOR
    if not isinstance(offer, dict) or set(offer) - {"mode", "steps", "grant"}:
        raise ValueError("invalid warm router offer")
    spec = dict(mode=offer.get("mode"), steps=offer.get("steps", workload.cap))
    if "grant" in offer:
        spec["grant"] = offer["grant"]
    arm = bind(spec, cap=workload.cap, sizing=sizing, nm=linked)
    groups = [g for g in whole["groups"] if g["role"] == "router"]
    if ([g["layer"] for g in groups] != list(range(description["layers"])) or
            description["sector_bytes"] != SECTOR):
        raise ValueError("incomplete warm router schedule")
    cart, end = memory.cart["native_cart"]
    capacity = whole["native_capacity"]
    scratch, _ = native_source(groups, capacity, cart)
    base, limit = memory.layout[0]
    for g in groups:
        if (g["kind"] != "native" or g["bootstrap"] or g["relocation"] != "fixed"
                or g["call_bytes"] != 73728 or len(g["requests"]) != 2):
            raise ValueError("unsupported V6 warm router group")
        first, last = g["requests"]
        if (first["lba"] != NATIVE_LBA + g["file_offset"] // SECTOR or
                first["skip"] != 224 or last["skip"] or first["pi_bytes"] != limit-base
                or last["lba"] != first["lba"] + first["sectors"]
                or first["pi_bytes"] + last["pi_bytes"] != PADDED):
            raise ValueError("warm router fragments differ from native view")
    if arm.grant:
        live = symbols(linked)
        if (base != arm.grant[0] or capacity > end-cart or
                live.get("scratch") != (scratch-64, scratch+capacity+64)):
            raise ValueError("warm router plan differs from linked buffer or scratch")
        others = [v for k,v in live.items() if k != "buffer"] + list(memory.layout[1:])
        if memory.read_only_arena:
            others.append(memory.read_only_arena)
        if any(lo < arm.grant[1] and base < hi for lo, hi in others):
            raise ValueError("warm router grant overlaps live storage")
    return spec


def bind_kernel_choices(*, files, options, link, out, audit, dense_capture=None):
    """Run after placement/credit and matrix overrides. Only write derived inputs."""
    from joint_queue_v8 import envelope
    opts = options["kernel_options"]
    linked = Path(link).read_text()
    program_source = _read(files["imem-plan"])
    program = program_source.get("program", program_source)
    description, whole, cold, split, mixed, precision, waves = (
        _read(files[key]) for key in ("model-description","whole-schedule","cold-schedule",
                                     "split-schedule","mixed-issue-plan","precision-plan","token-waves"))
    if not (mixed["memory"] == waves["memory"] == precision["memory"] and
            whole["layout"] == waves["layout"] == mixed["layout"]):
        raise ValueError("different kernel memory plans")
    workload = _workload(opts, split)
    queue = opts.get("queue_envelope")
    if queue:
        envelope(whole, _read(queue))
    homes = precision["homes"]
    position = SimpleNamespace(arena=tuple(homes["jp_landing_arena"]), landing=tuple(homes["hp_second"]))
    occupied = [position.arena, *waves["layout"]]
    chosen, split, v_info = _value(opts, program, description, split, files["cold-schedule"],
                                   waves, workload, occupied, linked)
    md = dict(waves["memory"])
    md.pop("read_only_arena", None)
    if chosen["v_kernel"] == value.FOLD:
        md = plan_read_only_arena(md, arena=chosen["v_fold_table"], occupied=occupied)
    memory = Memory.bind(md, waves["layout"], position)
    for row in (waves, mixed, precision):
        row["memory"] = md

    missing = [key for key in ("queue_envelope","router_confidence","router_prices") if not opts.get(key)]
    shell = not missing
    ap, ap_reason = _prep(opts, split, cold, waves, chosen, description, linked, whole, shell)
    if ap:
        split = ap["split"]
    masks = grant = None
    r_info = dict(reason="missing " + ", ".join(missing))
    if shell:
        router.certificate(Path(opts["router_confidence"]))
        policy = opts.get("router_policy", "selected")
        if policy not in ("cpu", "selected"):
            raise ValueError("unknown router policy")
        grant = opts.get("router_grant") if policy=="selected" else None
        scout = symbols(linked)
        result = select_router(whole,split,scout,grant=tuple(grant) if grant else None,
                               layout=router.LAYOUT,memory=memory,cold=cold,workload=workload,
                               prices=_read(opts["router_prices"]),certified=True,waves=waves,
                               planned_landing=_router_landing(scout, position, memory, grant))
        masks = [row["mask"] for row in result["tiles"]]
        r_info = dict(prices=result["prices"],decode=result["decode"],
                      tiles=[dict(layers=t["layers"],reason=t["workspace"]["reason"])
                             for t in result["tiles"]])
    basis = dict(value=v_info,router=r_info,ap=dict(reason=ap_reason, basis="incremental activation and deferral"))
    if dense_capture:
        contact = waves["audit"]["dense_cache"]
        contact["fixed_winner"] = (dict(scope="matrix handoffs outside dense replay") if
            whole.get("matrix_handoffs") else replay_dense(dense_capture["winner"],waves,whole,
                                                          description,dense_capture["marker"]))
    keys = ("router_prices","router_confidence","ap_prices","queue_envelope","v_prices","v_evidence")
    choices = dict(v_kernel=chosen["v_kernel"],router_masks=masks,router_grant=grant,ap=ap,
                   basis=basis,**{k:opts.get(k) for k in keys})
    if "q6h" in opts:
        # Reprice and bind complete epochs against this invocation's link, including sizing.
        from plan_measurements import select_q6h
        resident, q6h_basis = select_q6h(offer=opts["q6h"], program=chosen,
            description=description, workload=workload, linked=linked, split=split, whole=whole)
        if resident is not None:
            choices["q6h"] = resident
        # An unavailable offer must not change the incumbent's action identity.
        basis = dict(basis, q6h=q6h_basis)
    if "warm_router" in opts:
        if not shell:
            raise ValueError("warm router requires the router shell")
        choices["warm_router"] = _warm_router(opts["warm_router"], workload=workload,
            description=description, whole=whole, linked=linked, memory=memory,
            sizing=options.get("warm_router_sizing", False))

    def emit(key, obj):
        if key in files and _read(files[key]) == obj:
            return
        if "linked" in obj:
            obj = dict(obj, linked=str((files[key].parent / obj["linked"]).resolve()))
        path = Path(out) / ("kernel-" + key + ".json" if key!="kernel-choices" else "kernel-choices.json")
        with path.open("x") as stream:
            json.dump(obj,stream)
            stream.write("\n")
        files[key] = path.resolve()

    emit("imem-plan", dict(program_source, program=chosen) if "program" in program_source else chosen)
    for key,doc in (("precision-plan",precision),("mixed-issue-plan",mixed),
                    ("token-waves",waves),("split-schedule",split),("kernel-choices",choices)):
        emit(key,doc)
    audit["kernels"] = dict(v_kernel=chosen["v_kernel"],router_masks=masks,
                            ap_masks=ap["masks"] if ap and ap["applicable"] else None,basis=basis)


# Author · Console active_runtime · Codex GPT-6 · session ID unavailable

