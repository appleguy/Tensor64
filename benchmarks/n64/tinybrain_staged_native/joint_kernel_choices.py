"""Bind mixed-v6 selections to the ordinary router, split and IMEM passes."""
import json
import re
from pathlib import Path
import sys


def seed_program(source, description, incumbent, out):
    """Replay the deployed epochs using the measured implementations, before rebinding."""
    from planned_session import resize_program
    previous = json.loads(source.read_text())
    program = resize_program(description, previous.get("program", previous),
                             incumbent["strip"], "qw", q6_down=incumbent["q6_down"])
    program["v_kernel"] = incumbent["v_kernel"]
    target = out / "seed-program.json"
    target.write_text(json.dumps(program))
    return target


def router_offer(prices, info):
    """Only the exact prompt and decision cap own these modeled rows."""
    return next((row for row in prices.get("router_workloads", ())
                 if row["workload_info"] == info), None)


def expand_offers(kernel, out):
    """Expand compact measured columns and shared action patterns for the existing binders."""
    if "price_table" not in kernel and "schedule_table" not in kernel:
        return kernel
    prices = json.loads(Path(kernel["price_table"]).read_text())

    def emit(name, doc):
        path = out / (name + ".json")
        path.write_text(json.dumps(doc) + "\n")
        return str(path)

    def rows(key):
        table = prices[key]
        return [dict(zip(table["columns"], row, strict=True)) for row in table["values"]]

    if kernel.get("workload"):
        from planner_build import workload_info
        offer = router_offer(prices, workload_info(Path(kernel["workload"])))
        if offer is None:
            raise ValueError("no router prices for the bound workload")
        prices["router"]["values"] = offer["values"]
        return dict(kernel, router_grant=offer.get("grant"), router_prices=emit("offer-router", dict(
            kind=prices["router_kind"], source=prices["basis"]["router"], rows=rows("router"))))

    schedules = json.loads(Path(kernel["schedule_table"]).read_text())
    ap = rows("ap")
    for row in ap:
        for arm in ("cpu", "rsp"):
            row[arm] = dict(zip(("kernel_ticks", "sd_ticks", "pi_ticks", "other_ticks"),
                                row[arm], strict=True))

    def expand(item):
        if isinstance(item, list):
            return [expand(x) for x in item]
        if isinstance(item, dict):
            if "actions" in item:
                return dict(item, actions=schedules["patterns"][item["actions"]])
            return {k: expand(v) for k, v in item.items()}
        return item

    paths = {}
    for name in ("base", "t4", "t5", "t4+t5"):
        split = dict(schedules["base"])
        if "t4" in name:
            split["attention_runs"] = schedules["t4"]
        if "t5" in name:
            split["experts"] = schedules["t5"]
        paths[name] = Path(emit("offer-" + name, expand(split))).name
    return dict(kernel,
        v_evidence=emit("offer-evidence", dict(evidence=schedules["evidence"],
                                               occupied=schedules["occupied"], schedules=paths)),
        v_prices=emit("offer-value", dict(fitted=dict(candidates=rows("value")))),
        ap_prices=emit("offer-prep", dict(prompt=prices["prompt"], steps=prices["steps"],
                                          clock_hz=prices["clock_hz"], rows=ap,
                                          deferred_candidates=rows("defer"))),
        router_prices=emit("offer-router", dict(kind=prices["router_kind"], source=prices["basis"]["router"],
                                               rows=rows("router"))))


STALE_TEXT_LINK = 78


def text_link_mismatch(selected, nm, rom):
    """Check both the emitted bytes and the final sized map, never a scout."""
    from plan_measurements import _identity
    actual = dict(rom=rom, symbols=_identity(nm))
    return {k: dict(expected=selected[k], actual=v) for k, v in actual.items()
            if selected[k] != v}


def text_placement(path):
    """Consume the producer's choice. The linker verifies actual code addresses."""
    selected = json.loads(path.read_text())
    if (selected.get("schema") != "exec-down-v1" or selected.get("reservation") != 32
            or type(selected.get("offset")) is not int or selected["offset"] not in (0, 32)
            or type(selected.get("priced")) is not bool or not selected.get("reason")):
        raise ValueError("invalid exec-down-v1 selection")
    if selected["priced"]:
        incumbent = selected.get("incumbent_offset")
        if (type(incumbent) is not int or incumbent not in (0,32)
                or any(not isinstance(selected.get(key), str)
                       or not re.fullmatch("[a-f0-9]{64}", selected[key])
                       for key in ("rom", "symbols"))):
            raise ValueError("priced text placement requires measured ROM, symbols and incumbent")
    return selected


def bind_pages(files, envelope, out):
    """Describe the controller's implicit page cycle without moving any request."""
    from cart_pages_v6 import page_spans
    from joint_queue_v8 import envelope as validate
    schedule = json.loads(files["whole-schedule"].read_text())
    full = json.loads(Path(envelope).read_text())
    if "rolling_pages" in schedule:
        validate(schedule, full)
        return
    session = json.loads(files["session-plan"].read_text())
    pages = full["rolling_pages"][:session["selected"]["credits"]]
    schedule.update(rolling_pages=pages, rolling_domain=full["rolling_domain"])
    reserved = validate(schedule, full)
    from joint_placement_v8 import load
    placement = load(files["placement"], description=json.loads(files["model-description"].read_text()))
    page_spans(placement, reserved, schedule["rolling_domain"])
    for group in schedule["groups"]:
        if group["role"] == "bypass":
            for i, request in enumerate(group["requests"]):
                if request["cart"] != pages[i % len(pages)]:
                    raise ValueError("queue envelope would move an issued packet")
    target = out/"kernel-whole.json"
    target.write_text(json.dumps(schedule)+"\n")
    files["whole-schedule"] = target


def summary_for(paths, program):
    from linked_pages_v8 import value_choice
    doc = json.loads(paths["kernel-choices"].read_text())
    if doc["v_kernel"] != value_choice(program):
        raise ValueError("V kernel disagrees with the chosen IMEM program")
    ap = doc["ap"]
    if ap is not None and ap["split"] != json.loads(paths["split-schedule"].read_text()):
        raise ValueError("AP choices disagree with the final split")
    summary = dict(v_kernel=doc["v_kernel"], router_masks=doc["router_masks"],
                   ap_masks=ap["masks"] if ap and ap["applicable"] else None,
                   ap_reason=ap["reason"] if ap else None)
    if doc.get("q6h") is not None:
        summary["q6h_epochs"] = doc["q6h"]["epochs"]
    return summary


def configure(args):
    """Use the same arguments as explicit comparison builds, before lowering."""
    path = args.kernel_choices
    doc = json.loads(path.read_text())
    if doc.get("q6h") is not None and (args.q6h_observe or args.op6_observe):
        raise ValueError("planned Q6H conflicts with explicit Q6H or OP6 observation")
    if any((args.router_prefill, args.router_prices, args.router_linked,
            args.router_confidence, args.router_grant)):
        raise ValueError("choose either the planned kernels or an explicit router comparison")
    if doc.get("queue_envelope"):
        envelope = (path.parent/doc["queue_envelope"]).resolve()
        if args.queue_envelope and args.queue_envelope.resolve() != envelope:
            raise ValueError("kernel choices disagree with the queue envelope")
        args.queue_envelope = envelope
    if doc["router_masks"] is not None:
        args.router_prefill = "selected"
        args.router_prices = path.parent/doc["router_prices"]
        args.router_confidence = path.parent/doc["router_confidence"]
        if not args.mixed_link_scout:
            mixed = args.mixed_issue_plan
            args.router_linked = mixed.parent/json.loads(mixed.read_text())["linked"]
            args.router_grant = doc["router_grant"]
    return doc


def router_mask(choices, tiles):
    masks = choices["router_masks"]
    if len(masks) != len(tiles) or any(type(m) is not int or not 0 <= m <= 0x7ff for m in masks):
        raise ValueError("invalid per-tile router masks")
    return sum(mask << (12*i) for i,mask in enumerate(masks))


def standalone_q6h(bundle, offer, workload, audit):
    """Evaluate the completed ordinary schedule without seeding other kernels."""
    from joint_workload_v6 import load
    from linked_pages_v8 import value_choice
    from plan_measurements import select_q6h
    from router_choice_v6 import default_workload

    doc = json.loads(bundle.read_text())
    paths = {k: bundle.parent / v for k, v in doc["inputs"].items()}

    def read(key):
        return json.loads(paths[key].read_text())

    program = read("imem-plan")
    split = read("split-schedule")
    program = program.get("program", program)
    link = paths["mixed-issue-plan"].parent / read("mixed-issue-plan")["linked"]
    actual = load(workload, active_demand=split.get("active_demand", False)) if workload else default_workload()
    plan, basis = select_q6h(offer=offer, program=program, description=read("model-description"),
                             workload=actual, linked=link.read_text(), split=split, whole=read("whole-schedule"))
    if plan is None:
        return
    choices = dict(v_kernel=value_choice(program), router_masks=None, ap=None, q6h=plan)
    name = "kernel-choices.json"
    (bundle.parent / name).write_text(json.dumps(choices) + "\n")
    doc["inputs"]["kernel-choices"] = name
    doc.pop("reference_rom", None)
    bundle.write_text(json.dumps(doc, indent=2) + "\n")
    audit["kernels"] = dict(basis=dict(q6h=basis))
    (bundle.parent / "search.json").write_text(json.dumps(audit, indent=2) + "\n")


def q6h_pass(args, plan, description, mixed):
    """Size the selected controller, then verify the bound and emitted images."""
    from functools import partial

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"))
    import q6h_control

    apply = partial(q6h_control.apply, plan=plan)
    if args.mixed_link_scout:
        return apply, None

    doc = json.loads(args.imem_plan.read_text())
    program = doc.get("program", doc)
    check = partial(q6h_control.rebind, plan, program=program, description=description)
    # Q6H needs the selected mixed link even when the router runs on the CPU.
    linked = args.mixed_issue_plan.parent / mixed["linked"]
    check(nm=linked.read_text(), final=False)

    def verify(nm):
        return check(nm=nm, final=True)

    return apply, verify


def preparation(args, choices, workload):
    """Verify the selected actions both before emission and against final NM."""
    plan = choices["ap"]
    if not plan or not plan["applicable"]:
        return None
    whole = json.loads(args.whole_schedule.read_text())
    if (whole.get("matrix_handoffs") or len(whole["rolling_pages"]) != 4 or
            not args.strict_tickets or args.router_prefill != "selected"):
        raise ValueError("AP requires joined four-credit router boundaries")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tinybrain_packed_kernels"))
    import activation_plan as ap
    docs = [json.loads(path.read_text()) for path in (args.split_schedule, args.cold_schedule,
            args.token_waves, args.imem_plan, args.model_description)]
    shape = dict(prompt=len(workload.prompt), steps=workload.cap)
    if args.mixed_link_scout:
        # The scout has no workspace authority. Its plan only sizes the code.
        return ap, plan, None
    path = choices.get("ap_prices")
    prices = json.loads((args.kernel_choices.parent/path).read_text()) if path else None

    def verify(nm):
        return ap.rebind(plan, *docs, nm, prices, **shape)

    return ap, verify(args.router_linked.read_text()), verify


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
