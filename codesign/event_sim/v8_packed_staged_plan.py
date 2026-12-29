"""Export a staged V8 transport plan for the linked live-route gate reader."""
import argparse
import json
from pathlib import Path


def export_staged_plan(plan, *, cart_slots, ram_slots, issue_order=None):
    """Assign slot indexes within each batch and spell out transfer lifetimes.

    Slot requirements are relative to the live grants. The transport checks
    real ranges, exclusivity, tickets and instantaneous engine status.
    """
    if not 1 <= cart_slots <= 4 or not 1 <= ram_slots <= 4:
        raise ValueError("each slot pool must have between one and four slots")
    if (plan["schema"], plan["order"]) != ("tick-packed-reader-plan-v1", "linked_band_major"):
        raise ValueError("staged export requires the linked band-major reader plan")

    all_requests = [row["op_id"] for expert in plan["experts"] for row in expert["requests"]]
    if issue_order is None:
        issue_order = all_requests
    if len(set(all_requests)) != len(all_requests) or sorted(issue_order) != sorted(all_requests):
        raise ValueError("issue order must contain each original request once")

    cart_bytes = [0] * cart_slots
    ram_bytes = [0] * ram_slots
    batches = []
    routes_ready = "route_and_prepare"
    entry = routes_ready
    ordinal = 0
    for expert in plan["experts"]:
        requests = {row["op_id"]: row for row in expert["requests"]}
        order = issue_order[ordinal:ordinal + len(requests)]
        if (len(requests) != 16 or set(order) != set(requests)
                or len(expert["gate_drains"]) != 1):
            raise ValueError("candidate order crosses a native down boundary or changes batch shape")

        rows = []
        gate_releases = {}
        for i, key in enumerate(order):
            request = requests[key]
            cart_slot = i % cart_slots
            ram_slot = i % ram_slots
            cart_bytes[cart_slot] = max(cart_bytes[cart_slot], request["backing_bytes"])
            ram_bytes[ram_slot] = max(ram_bytes[ram_slot], request["valid_bytes"])
            previous = order[i - 1] if i else None
            sd_after = list(dict.fromkeys((routes_ready, entry)))
            pi_after = [key + ".sd_ready"]
            use_after = [key + ".pi_ready"]
            if previous is not None:
                sd_after.append(previous + ".sd_ready")
                pi_after.append(previous + ".pi_ready")
                use_after.append(previous + ".release")
            if i >= cart_slots:
                sd_after.append(order[i - cart_slots] + ".pi_ready")
            if i >= ram_slots:
                pi_after.append(order[i - ram_slots] + ".release")
            row_start = request["row_start"]
            if request["stage"] == "gate":
                gate_releases[row_start] = key + ".release"
            elif row_start not in gate_releases:
                raise ValueError("up consumer precedes matching gate")
            else:
                use_after.append(gate_releases[row_start])

            uses = [f"{key}.use.p{p}" for p in request["position_ids"]]
            rows.append(dict(
                ordinal=i, op_id=key, packet_id=request["packet_id"],
                cart_slot=cart_slot, ram_slot=ram_slot,
                image_offset=request["image_offset"], sd_bytes=request["backing_bytes"],
                pi_bytes=request["valid_bytes"], consumers=request["consumers"],
                sd_issue_after=list(dict.fromkeys(sd_after)), pi_issue_after=list(dict.fromkeys(pi_after)),
                first_use_after=list(dict.fromkeys(use_after)),
                consumer_events=uses, release_after=uses,
                cart_lease=[key + ".sd_issue", key + ".pi_ready"],
                ram_lease=[key + ".pi_issue", key + ".release"],
            ))
        drain = expert["gate_drains"][0]["op_id"]
        completion = expert["completion"]
        batches.append(dict(expert=expert["expert"], entry_after=entry,
                            request_offset=ordinal, requests=rows,
                            drain=dict(op_id=drain, after=order[-1] + ".release"),
                            native_down=dict(after=drain, completion=completion)))
        entry = completion
        ordinal += len(order)

    return dict(schema="tick-packed-staged-plan-v1", layer=plan["layer"],
                position_routes=plan["position_routes"], issue_order=issue_order,
                required_slot_bytes=dict(cart=cart_bytes, ram=ram_bytes),
                runtime_guards=dict(sd_issue=["sd_idle", "pi_idle", "cart_free"],
                                    pi_issue=["pi_idle", "cart_ready", "ram_free"],
                                    first_use=["joined_ram", "live_position_ready"],
                                    release=["all_consumers_acknowledged"]),
                batches=batches, combine_after=entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--cart-slots", type=int, required=True)
    parser.add_argument("--ram-slots", type=int, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.order.read_text())["issue_order"] if args.order else None
    plan = export_staged_plan(json.loads(args.plan.read_text()), cart_slots=args.cart_slots,
                              ram_slots=args.ram_slots, issue_order=candidate)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
