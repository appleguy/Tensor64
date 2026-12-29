"""Export the linked V8 gate/up reader's live-position fanout for ordered replay."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

from .v8_packed_schedule import index_manifest

TSV_COLUMNS = (
    "seq", "count", "phase", "layer", "op_id", "request_id", "packet_id", "lease_id",
    "consumer_id", "event", "rail", "cause", "detail",
)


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


def parse_observed_tsv(text, operation_ids):
    """Normalize post-handback TSV and resolve the decision's numeric operation IDs."""
    lines = iter(text.splitlines())
    identity = [field.partition("=") for field in next(lines, "").split("\t")]
    header = {key: value for key, _, value in identity}
    if len(header) != len(identity) or any(not key or not sep for key, sep, _ in identity):
        raise ValueError("invalid packed TSV header")
    if (header.get("schema"), header.get("source")) != ("tick-packed-events-v1", "observed"):
        raise ValueError("expected observed packed TSV")
    if tuple(next(lines, "").split("\t")) != TSV_COLUMNS:
        raise ValueError("invalid packed TSV columns")
    for key in ("origin_count", "hz", "capacity", "emitted", "lost", "complete"):
        header[key] = int(header[key])
    if (header["hz"] <= 0 or header["complete"] not in (0, 1)
            or not 0 <= header["emitted"] <= header["capacity"] or header["lost"] < 0):
        raise ValueError("invalid packed TSV clock or coverage")

    events = []
    previous = 0
    for seq, line in enumerate(lines):
        fields = line.split("\t")
        if len(fields) != len(TSV_COLUMNS):
            raise ValueError("invalid packed TSV event")
        row = dict(zip(TSV_COLUMNS, fields, strict=True))
        for key in ("seq", "count", "layer", "request_id", "packet_id", "lease_id", "consumer_id", "detail"):
            row[key] = int(row[key])
        if row["seq"] != seq or row["count"] < previous:
            raise ValueError("packed TSV sequence or clock runs backwards")
        previous = row["count"]
        operation = str(int(row["op_id"]))
        if operation != "0" and operation not in operation_ids:
            raise ValueError(f"unknown packed TSV operation {operation}")
        row["op_id"] = None if operation == "0" else operation_ids[operation]
        row["wait_for"] = row["cause"]
        events.append(row)
    if len(events) != header["emitted"]:
        raise ValueError("packed TSV row count differs from emission count")
    return dict(header, events=events)


def join_observed_waits(plan, receipt, *, issue_order=None):
    """Attach actual wait brackets. A missing or incomplete stamp is not zero wait."""
    if receipt["schema"] != "tick-packed-events-v1" or receipt["source"] != "observed":
        raise ValueError("expected an observed packed event receipt")
    request_order = [row["op_id"] for expert in plan["experts"] for row in expert["requests"]]
    if issue_order is not None and sorted(issue_order) != sorted(request_order):
        raise ValueError("candidate order must contain every original request exactly once")
    op_ids = {"route_and_prepare", "combine", *request_order}
    for expert in plan["experts"]:
        op_ids.update(row["op_id"] for row in expert["gate_drains"])
        op_ids.add(expert["completion"])
    complete = receipt["complete"] and not receipt["lost"]
    if issue_order is not None or receipt.get("plan_id") == plan["order"]:
        expected = request_order if issue_order is None else issue_order
        for rail in ("fixture", "reader"):
            observed = [event["op_id"] for event in receipt["events"]
                        if (event.get("rail"), event["event"]) == (rail, "issue")]
            if observed and (observed != expected[:len(observed)]
                             or (complete and len(observed) != len(expected))):
                raise ValueError(f"{rail} issue order differs from the reader plan or operation map")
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
    if complete and pending:
        raise ValueError("unclosed wait in complete receipt")
    return dict(plan, observed_waits=dict(
        hz=receipt["hz"], complete=complete, lost=receipt["lost"],
        coverage=receipt.get("coverage"), intervals=intervals,
        clock_id=receipt.get("clock_id"), plan_id=receipt.get("plan_id"),
        unresolved=[dict(op_id=op, wait_for=rail, begin=count)
                    for (op, rail), count in pending.items()],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Full publisher manifest file or - for stdin")
    parser.add_argument("routes", type=Path, help="Ordered {id, experts} rows from a route receipt")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--position-major", action="store_true")
    parser.add_argument("--receipt", type=Path, help="Observed JSON or TSV for this layer and gate plan")
    parser.add_argument("--operation-ids", type=Path, help="TSV numeric-to-plan operation ID mapping as JSON")
    parser.add_argument("--candidate-order", type=Path, help="Validate reader or fixture issue order against the solver JSON")
    args = parser.parse_args()
    manifest = json.load(sys.stdin) if args.manifest == "-" else json.loads(Path(args.manifest).read_text())
    plan = export_gate_plan(manifest, args.layer,
                            json.loads(args.routes.read_text()), position_major=args.position_major)
    if args.receipt:
        text = args.receipt.read_text()
        receipt = (parse_observed_tsv(text, json.loads(args.operation_ids.read_text()))
                   if args.operation_ids else json.loads(text))
        issue_order = json.loads(args.candidate_order.read_text())["issue_order"] if args.candidate_order else None
        plan = join_observed_waits(plan, receipt, issue_order=issue_order)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
