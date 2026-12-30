"""Bind mixed-v6 selections to the ordinary router, split and IMEM passes."""
import json
from pathlib import Path
import sys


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
    return dict(v_kernel=doc["v_kernel"], router_masks=doc["router_masks"],
                ap_masks=ap["masks"] if ap and ap["applicable"] else None,
                ap_reason=ap["reason"] if ap else None)


def configure(args):
    """Use the same arguments as explicit comparison builds, before lowering."""
    path = args.kernel_choices
    doc = json.loads(path.read_text())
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
