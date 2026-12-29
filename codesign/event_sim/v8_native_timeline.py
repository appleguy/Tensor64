"""Reconcile native answer aggregates and independently timed staging windows."""
import argparse
from bisect import bisect_right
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
    return dict(wall_count=end - origin, origin_count=origin, span_count=dict(totals),
                exclusive_count=exclusive(edges), requests=rows,
                staged_bytes=sum(row["sectors"] * 512 for row in rows))


def exclusive(edges):
    active, bins = Counter(), Counter()
    last = 0
    for tick, delta in sorted(edges.items()):
        labels = "+".join(sorted(k for k, n in active.items() if n)) or "unmarked"
        if tick > last:
            bins[labels] += tick - last
        active.update(delta)
        last = tick
    return dict(bins)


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


def rate_cases(sd_bytes, pi_bytes, hz):
    """Price conditional payload occupancy without counting concurrent service twice."""
    cases = {}
    for name, sd, pi in (("owner", 20_000_000, 50_000_000),
                         ("joint_profile6", 23_106_000, 51_100_000)):
        sd_count, pi_count = floor_counts(sd_bytes, hz, sd), floor_counts(pi_bytes, hz, pi)
        cases[name] = dict(sd_count=sd_count, pi_count=pi_count,
                           ideal_joint_count=max(sd_count, pi_count),
                           serial_count=sd_count + pi_count,
                           sd_bytes_per_second=sd, pi_bytes_per_second=pi)
    return cases


def token_timeline(aggregate, capture):
    """Reconcile the first live decode on one observed clock and the separate r3 control."""
    trace = capture["token_trace"]
    stamp = trace["trace"]
    if trace["schema"] != "tbtp-observed-v1" or not trace["waits"]["complete"]:
        raise ValueError("no complete physical token trace")
    hz = aggregate["hz"]
    if hz != capture["boot"]["hz"] or capture["ids"] != aggregate["workload"]["predictions"]:
        raise ValueError("token trace/control identity or clock mismatch")
    index = stamp["step"]
    control = aggregate["arms"]["overlap"]["decisions"][index]
    meter = capture["tokens"][index]
    if control["id"] != stamp["output"] or meter["id"] != stamp["output"]:
        raise ValueError("token trace chose another control decision")
    origin, stop = stamp["lo"], stamp["hi"]
    edges = defaultdict(Counter, {0: Counter(), stop - origin: Counter()})
    observed = Counter()
    bytes_by_rail = Counter(dict(staged=0, sdk=0))
    calls_by_rail = Counter(dict(staged=0, sdk=0))
    rows = []

    def include(label, lo, hi):
        if not origin <= lo <= hi <= stop:
            raise ValueError(f"{label} interval outside decision")
        observed[label] += hi - lo
        if lo != hi:
            edges[lo - origin][label] += 1
            edges[hi - origin][label] -= 1

    for row in trace["requests"]:
        ticks = row["ticks"]
        use = row["use"]
        rail = "sdk" if row["rail"] else "staged"
        bytes_by_rail[rail] += row["sectors"] * 512
        calls_by_rail[rail] += 1
        if rail == "sdk":
            include("sdk_call", ticks["lo"], ticks["hi"])
        else:
            include("sd_window", ticks["sd_lo"], ticks["sd_result"])
            include("pi_window", ticks["pi_lo"], ticks["pi_join"])
            include("cart_lease", ticks["sd_lo"], ticks["pi_join"])
            include("rdram_lease", ticks["pi_lo"], use["last"])
        if use["lo"]:
            include("cpu_use", use["lo"], use["hi"])
            include("retained_tail", use["hi"], use["last"])
        rows.append(dict(
            row, offset_counts={k: v - origin for k, v in ticks.items()},
            use_offsets={k: v - origin if v else None for k, v in use.items()},
        ))

    phases = [dict(row, lo_offset=row["lo"] - origin, hi_offset=row["hi"] - origin)
              for row in trace["core"]]
    for phase in phases:
        include(f"phase:{phase['id']}", phase["lo"], phase["hi"])
    # Lease occupancy overlaps work and cannot be a bucket in the wall partition.
    wall_edges = {tick: Counter({k: n for k, n in delta.items() if not k.endswith("_lease")})
                  for tick, delta in edges.items()}
    bins = Counter()
    by_phase = defaultdict(Counter)
    for name, counts in exclusive(wall_edges).items():
        labels = [] if name == "unmarked" else name.split("+")
        phase = next((label for label in labels if label.startswith("phase:")), "outside_core")
        active = "+".join(label for label in labels if label != phase) or "unmarked"
        bins[active] += counts
        by_phase[phase][active] += counts
    for phase in phases:
        phase["exclusive_count"] = dict(by_phase[f"phase:{phase['id']}"])
    summary = defaultdict(Counter)
    starts = [row["lo"] for row in phases]
    names = ("embed", "attention_projection", "ffn_mix", "head")
    for phase in phases:
        stats = summary[names[phase["kind"]]]
        stats["wall_count"] += phase["hi"] - phase["lo"]
        for label, n in phase["exclusive_count"].items():
            for component in label.split("+"):
                stats[f"{component}_count"] += n
    for row in rows:
        first = row["use"]["lo"] or row["ticks"].get("lo")
        j = bisect_right(starts, first) - 1
        name = names[phases[j]["kind"]] if j >= 0 and first < phases[j]["hi"] else "unassigned"
        rail = "sdk" if row["rail"] else "staged"
        summary[name][f"{rail}_bytes"] += row["sectors"] * 512
        summary[name][f"{rail}_calls"] += 1
    staged = bytes_by_rail["staged"]
    bracket_rates = {}
    for label, rail in (("sd_window", "staged"), ("pi_window", "staged"), ("sdk_call", "sdk")):
        clocks = sum(n for key, n in bins.items() if label in key.split("+"))
        bracket_rates[label] = bytes_by_rail[rail] * hz / clocks if clocks else None
    out = dict(
        schema="tick-native-decode-resource-timeline-v1", hz=hz, decision=stamp,
        r3_control=control, instrumented_callback_meter=meter, sense=trace["sense"],
        core_phases=phases, requests=rows, waits=trace["waits"],
        phase_totals={k: dict(v) for k, v in summary.items()},
        exclusive_count=dict(bins), observed_window_count={
            k: n for k, n in observed.items() if not k.startswith("phase:")
        },
        outside_core_count=dict(by_phase["outside_core"]),
        bytes_by_rail=dict(bytes_by_rail), calls_by_rail=dict(calls_by_rail),
        bracket_bytes_per_second=bracket_rates,
        attribution_scope={
            "exclusive_count": "Combinations of observed brackets, not a breakdown of backend occupancy.",
            "unmarked": "No included bracket; may contain useful compute, synchronization, or other work.",
            "cart_lease_and_rdram_lease": "Gross lease occupation across requests; not elapsed.",
            "progress_and_tail": "Guest host accounting; may nest in observed brackets.",
            "sdk_call": "Opaque combined SDK bracket; no inner SD/PI samples.",
            "joint_profile6": "Separate disjoint-stream physical donor; not measured stock token service.",
        },
        staged_payload_floors=rate_cases(staged, staged, hz),
        modeled_48_mib_residency={
            "conditional_grant": [0x00800000, 0x03800000], "scratch_pages": 2,
            "calls_sd": 570, "calls_pi": 964, "sd_bytes": 35_339_264, "pi_bytes": 67_320_832,
            "payload_floors": rate_cases(35_339_264, 67_320_832, hz),
            "scope": "Saved .348 b18 decode1 census, no residency in the instrumented guest.",
        },
        logical_all_bytes_sensitivity=rate_cases(meter["sectors"] * 512, meter["sectors"] * 512, hz),
        unknown_count=dict.fromkeys(UNSENSED) | {"rsp": 0},
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("trace_capture", type=Path, help="capture JSON with a verified TBTR result")
    parser.add_argument("--usb-log", type=Path, help="independently verify the original raw log")
    parser.add_argument("--idle", "--idle-recovery", dest="idle", type=Path,
                        help="separate physical idle or exact-log recovery receipt")
    parser.add_argument("--decision", type=int, default=21661)
    parser.add_argument("--token", action="store_true", help="read a TBTP live token capture instead")
    args = parser.parse_args()
    with args.aggregate.open() as aggregate, args.trace_capture.open() as trace:
        capture = json.load(trace)
        decoded = capture["result"]
        if args.usb_log:
            from scripts.q8_capture_log import verify

            fixture = "tinybrain-token-trace" if args.token else "tinybrain-sd-trace"
            replayed = verify(fixture, args.usb_log.read_bytes())
            if replayed != decoded:
                raise ValueError("original trace log disagrees with receipt")
        reference = json.load(aggregate)
        result = token_timeline(reference, decoded) if args.token else timeline(reference, decoded, args.decision)
    result["capture_status"] = capture.get("status")
    result["raw_log_replayed"] = args.usb_log is not None
    if args.idle:
        with args.idle.open() as recovery:
            idle = json.load(recovery)
        if (idle["status"], idle["state"], idle["terminal"]) != ("complete", "idle", "SAVE_DMA_COMPLETE,DONE"):
            raise ValueError("idle recovery did not complete")
        if (idle["start_zhash"] != capture["rom_zhash"]
                or not idle["readback_verified"]
                or not idle["sram_before"] == idle["sram_after"] == capture["sram_after"]):
            raise ValueError("idle evidence does not bind the original guest receipt")
        failed_guest = idle.get("failed_guest_receipt")
        if failed_guest is not None and failed_guest != str(args.trace_capture.resolve()):
            raise ValueError("separate recovery belongs to another failed capture")
        result["idle_recovery"] = str(args.idle)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
