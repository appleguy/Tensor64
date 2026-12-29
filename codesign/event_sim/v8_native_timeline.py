"""Reconcile native answer aggregates and independently timed staging windows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

SPANS = {
    "sd_host_post": ("sd_lo", "sd_hi"),
    "sd_pending_to_observation": ("sd_hi", "sd_result"),
    "pi_issue": ("pi_lo", "pi_hi"),
    "pi_pending_to_observation": ("pi_hi", "pi_idle"),
    "pi_handback": ("pi_idle", "pi_join"),
    "cpu_staged_consumer": ("use_lo", "use_hi"),
    "retained_sector_tail": ("use_hi", "last_use"),
}
GROUPS = {
    **dict.fromkeys(("sd_host_post", "sd_pending_to_observation"), "sd_window"),
    **dict.fromkeys(("pi_issue", "pi_pending_to_observation", "pi_handback"), "pi_window"),
    "cpu_staged_consumer": "cpu_use",
    "retained_sector_tail": "retained_tail",
}
UNSENSED = (
    "cpu_other", "rsp", "sd_dat", "pi_wire", "cart_sdram", "fpga", "rdram",
    "true_idle_by_cause",
)


def partition(check, requests):
    """Return disjoint bracket combinations and measured request-relative spans."""
    origin, end = check["lo"], check["hi"]
    edges = defaultdict(Counter, {0: Counter(), end - origin: Counter()})
    totals = Counter(dict.fromkeys(SPANS, 0))
    rows = []
    for request in requests:
        offsets = {k: v - origin for k, v in request["ticks"].items()}
        if not 0 <= min(offsets.values()) <= max(offsets.values()) <= end - origin:
            raise ValueError("request outside its CHECK window")
        rows.append({**{k: request[k] for k in request if k != "ticks"}, "offset_counts": offsets})
        for span, (start, stop) in SPANS.items():
            lo, hi = offsets[start], offsets[stop]
            if hi < lo:
                raise ValueError(f"inverted {span}")
            if lo == hi:
                continue
            edges[lo][GROUPS[span]] += 1
            edges[hi][GROUPS[span]] -= 1
            totals[span] += hi - lo
    active, bins = Counter(), Counter()
    last = 0
    for tick, delta in sorted(edges.items()):
        labels = "+".join(sorted(k for k, n in active.items() if n)) or "unmarked"
        if tick > last:
            bins[labels] += tick - last
        active.update(delta)
        last = tick
    return dict(wall_count=end - origin, origin_count=origin, span_count=dict(totals),
                exclusive_count=dict(bins), requests=rows,
                staged_bytes=sum(row["sectors"] * 512 for row in rows))


def floor_counts(nbytes, hz, rate):
    return (nbytes * hz + rate - 1) // rate


def timeline(aggregate, trace, decision_id=21661, *, pi_bps=50_000_000, sd_bps=24_448_900):
    """Bind a verified Tick aggregate and TBTR decode without joining their clocks."""
    if aggregate["schema"] != "tick-native-receipt-v1" or trace["schema"] != "tbtr-observed-v1":
        raise ValueError("unsupported receipt schema")
    hz = aggregate["hz"]
    if not trace["timing_usable"] or hz != trace["plan"]["hz"] or min(pi_bps, sd_bps) <= 0:
        raise ValueError("invalid trace clock, capture, or rate")
    decisions = {}
    for name, arm in aggregate["arms"].items():
        rows = [row for row in arm["decisions"] if row["id"] == decision_id]
        if len(rows) != 1:
            raise ValueError(f"{name}: decision ID is absent or ambiguous")
        row = rows[0]
        meter = row["decision"]
        decisions[name] = dict(
            index=row["index"], wall_count=meter["ticks"], foreground_read_count=meter["read_ticks"],
            outside_foreground_count=meter["other_ticks"], logical_callback_bytes=meter["bytes"],
            logical_callback_calls=meter["calls"], output_piece_count=row["piece"]["ticks"],
            first_prefill_count=arm["decisions"][0]["decision"]["ticks"],
            request_mount_count=arm["phases"]["mount"]["ticks"], request_init_count=arm["phases"]["init"]["ticks"],
            resource_offsets=None, sd_physical_bytes=None, pi_physical_bytes=None,
        )
    windows = {}
    for name, arm in trace["arms"].items():
        window = partition(arm["check"], arm["requests"])
        size = window["staged_bytes"]
        window["hypothetical_payload_counts"] = dict(
            sd=floor_counts(size, hz, sd_bps), pi=floor_counts(size, hz, pi_bps),
        )
        for resource in ("sd", "pi"):
            group = f"{resource}_window"
            window[f"{resource}_bracket_bytes_per_second"] = size * hz / sum(
                n for key, n in window["exclusive_count"].items() if group in key.split("+")
            )
        windows[name] = window
    return dict(
        schema="tick-native-resource-timeline-v1", hz=hz, decision_id=decision_id,
        decision=decisions, prefill_layer=windows,
        unsensed_counts=dict.fromkeys(UNSENSED),
        donor_payload_bytes_per_second=dict(pi=pi_bps, sd=sd_bps),
        donor_scope="Conditional fast PI and joint SD donor; neither is a proven ceiling on ordinary SD.",
        trace_scope="One b18 prefill layer, 23 inputs. Request brackets are sampled host observations.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("trace_capture", type=Path, help="capture JSON with a verified TBTR result")
    parser.add_argument("--usb-log", type=Path, help="independently verify the original raw log")
    parser.add_argument("--idle-recovery", type=Path, help="separate exact-log recovery receipt")
    parser.add_argument("--decision", type=int, default=21661)
    args = parser.parse_args()
    with args.aggregate.open() as aggregate, args.trace_capture.open() as trace:
        capture = json.load(trace)
        decoded = capture["result"]
        if args.usb_log:
            from scripts.q8_capture_log import verify

            if verify("tinybrain-sd-trace", args.usb_log.read_bytes()) != decoded:
                raise ValueError("original TBTR log disagrees with receipt")
        result = timeline(json.load(aggregate), decoded, args.decision)
    result["capture_status"] = capture.get("status")
    result["raw_log_replayed"] = args.usb_log is not None
    if args.idle_recovery:
        with args.idle_recovery.open() as recovery:
            idle = json.load(recovery)
        if (idle["status"], idle["state"], idle["terminal"]) != ("complete", "idle", "SAVE_DMA_COMPLETE,DONE"):
            raise ValueError("idle recovery did not complete")
        if (idle["failed_guest_receipt"] != str(args.trace_capture.resolve())
                or idle["start_zhash"] != capture["rom_zhash"]
                or not idle["readback_verified"]
                or not idle["sram_before"] == idle["sram_after"] == capture["sram_after"]):
            raise ValueError("idle evidence does not bind the original guest receipt")
        result["idle_recovery"] = str(args.idle_recovery)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
