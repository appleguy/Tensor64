"""Export the linked V8 gate/up reader's live-position fanout for ordered replay."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

from .v8_packed_schedule import index_manifest


def export_gate_plan(manifest, layer, positions, *, position_major=False):
    """Bind one routed layer. Positions must come from an identified route receipt."""
    source = index_manifest(manifest)
    selected = defaultdict(list)
    for position in positions:
        ranks = position["experts"]
        if len(ranks) != len(set(ranks)):
            raise ValueError("duplicate expert in one position")
        for rank, expert in enumerate(ranks):
            selected[expert].append(dict(position_id=position["id"], rank=rank))
    position_ids = [position["id"] for position in positions]
    if position_ids != sorted(set(position_ids)):
        raise ValueError("position IDs must be unique and in reader order")

    experts = []
    previous = "route_and_prepare"
    for expert, consumers in sorted(selected.items()):
        requests = []
        drains = []
        batches = [[consumer] for consumer in consumers] if position_major else [consumers]
        for batch in batches:
            for stage in ("gate", "up"):
                for row in range(0, 512, 64):
                    extent = source[f"blk.{layer}.ffn_{stage}_exps.weight:{expert}:{row}"]
                    if (extent["rows"], extent["cols"], extent["valid_bytes"], extent["padded_bytes"]) != (
                        64, 768, 28416, 28672
                    ):
                        raise ValueError("extent does not match linked Q4 projection")
                    op_id = f"l{layer}.e{expert}.{stage}.{row}.p{batch[0]['position_id']}"
                    requests.append(dict(
                        op_id=op_id, packet_id=extent["id"], layer=layer, expert=expert,
                        stage=stage, row_start=row, image_offset=extent["offset"],
                        valid_bytes=extent["valid_bytes"], backing_bytes=extent["padded_bytes"],
                        position_ids=[consumer["position_id"] for consumer in batch],
                        consumers=batch, route_predecessor="route_and_prepare",
                        synchronous_predecessor=previous, lease_slot="gate_landing_0",
                    ))
                    previous = op_id + ".release"
            drain_id = f"l{layer}.e{expert}.p{batch[0]['position_id']}.gate_drain"
            drains.append(dict(op_id=drain_id, predecessor=previous))
            previous = drain_id
        completion = f"l{layer}.e{expert}.native_down_done"
        experts.append(dict(expert=expert, requests=requests, consumers=consumers,
                            gate_drains=drains, down_predecessor=previous, completion=completion))
        previous = completion
    return dict(schema="tick-packed-reader-plan-v1", layer=layer, position_ids=position_ids,
                order="position_major_control" if position_major else "linked_band_major",
                capacity=dict(gate_landing_slots=1, required_payload_bytes=28672,
                              cart_grant=None), experts=experts, position_routes=positions,
                combine_predecessor=previous,
                observed_waits=None)


def join_observed_waits(plan, receipt):
    """Attach actual wait brackets. A missing or incomplete stamp is not zero wait."""
    if receipt["schema"] != "tick-packed-events-v1" or receipt["source"] != "observed":
        raise ValueError("expected an observed packed event receipt")
    op_ids = {r["op_id"] for expert in plan["experts"] for r in expert["requests"]}
    pending = {}
    intervals = []
    for event in receipt["events"]:
        kind = event["event"]
        if kind not in ("wait_begin", "wait_end"):
            continue
        op = event["op_id"]
        if op not in op_ids:
            raise ValueError(f"unmatched wait operation: {op}")
        key = op, event["wait_for"]
        count = event["count"]
        if kind == "wait_begin":
            if key in pending:
                raise ValueError(f"duplicate open wait: {key}")
            pending[key] = count
        elif key not in pending or count < pending[key]:
            raise ValueError(f"unmatched wait end: {key}")
        else:
            intervals.append(dict(op_id=op, wait_for=key[1], begin=pending.pop(key), end=count))
    complete = receipt["complete"] and not receipt["lost"]
    if complete and pending:
        raise ValueError("unclosed wait in complete receipt")
    return dict(plan, observed_waits=dict(
        hz=receipt["hz"], complete=complete, intervals=intervals,
        unresolved=[dict(op_id=op, wait_for=rail, begin=count)
                    for (op, rail), count in pending.items()],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Full publisher manifest file or - for stdin")
    parser.add_argument("routes", type=Path, help="Ordered {id, experts} rows from a route receipt")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--position-major", action="store_true")
    parser.add_argument("--receipt", type=Path, help="Observed event rows for this layer and gate plan")
    args = parser.parse_args()
    manifest = json.load(sys.stdin) if args.manifest == "-" else json.loads(Path(args.manifest).read_text())
    plan = export_gate_plan(manifest, args.layer,
                            json.loads(args.routes.read_text()), position_major=args.position_major)
    if args.receipt:
        plan = join_observed_waits(plan, json.loads(args.receipt.read_text()))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
