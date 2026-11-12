#!/usr/bin/env python3
"""Explain ring-DMA gaps in the two-token default-off G3 PI cause probe.

These are CPU-observed software events, not physical PI_BUS_BUSY edges. Distinct
competing causes are preserved rather than manufacturing an exclusive split.
"""
from __future__ import annotations
import argparse
import collections
import csv
import json
from pathlib import Path

from .pi_timeline import HZ, TICKS_MS, WRAP, kv

START = {1: "shared", 90: "expert"}
END = {67: "shared", 68: "expert"}
REFUSED = {1: "other_pi_owner", 2: "route_not_ready", 3: "route_invalid"}
NO_ISSUE = {1: "dma_still_pending", 2: "scheduler_stopped", 3: "sd_hold",
            4: "all_loads_issued", 5: "ring_slot_occupied", 6: "hardware_refusal",
            7: "expert_deferred", 8: "expert_region_occupied"}
CAUSE_EVENTS = {69, 70, 71, 72, 73, 81, 82, 85, 86, 14, 15, 19, 20,
                21, 22, 25, 26, 27, 83, 84, 91}


def read_probe(log: Path):
    events = []
    lost = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("T64EDGE,META,"):
            meta = kv(line)
            lost = meta.get("lost_main", 0) + meta.get("lost_irq", 0)
        if line.startswith("T64EDGE,EVENT,"):
            events.append(kv(line))
    if lost is None or lost:
        raise ValueError(f"probe lost events or missing META: {lost}")
    if not events:
        raise ValueError("no T64EDGE probe events")
    base = events[0]["tick"]
    for e in events:
        dt = (e["tick"] - base) % WRAP
        if dt >= WRAP // 2:
            raise ValueError("probe capture exceeds unambiguous CP0 tick window")
        e["abs"] = dt
    if any(b["abs"] < a["abs"] for a, b in zip(events, events[1:])):
        raise ValueError("probe events are not timestamp-ordered")
    # The ring probe spans two token boundaries; tail of previous token
    # might already be in flight at the start.
    bounds = {e["id"]: e["abs"] for e in events if e["event"] == 83}
    ends = {e["id"]: e["abs"] for e in events if e["event"] == 84}
    return events, bounds, ends


def candidates(evs):
    tags = []
    for e in evs:
        code = e["event"]
        if code == 69:
            tags.append(NO_ISSUE.get(e["detail"], "unknown_refusal"))
        elif code == 85:
            tags.append(REFUSED.get(e["detail"], "unknown_shared_refusal"))
        elif code == 86:
            tags.append(REFUSED.get(e["detail"], "unknown_expert_refusal"))
        elif code in (70, 71):
            tags.append("expert_region_occupied")
        elif code in (81, 82):
            tags.append("ring_retirement_transition")
        elif code in (25, 26, 21, 22):
            tags.append("sd_service_or_wait")
        elif code in (14, 15):
            tags.append("cpu_ring_fence")
        elif code == 72:
            tags.append("shared_issuable_at_observation")
        elif code == 73:
            tags.append("expert_issuable_at_observation")
        elif code == 91:
            tags.append("route_published")
        elif code in (19, 20):
            tags.append("layer_compute")
    return list(dict.fromkeys(tags))


def analyze(log):
    events, begin, end = read_probe(log)
    gaps = []
    previous_end = None
    pending = None
    for ix, e in enumerate(events):
        code, t, key = e["event"], e["abs"], e["id"]
        if code in START:
            phase = START[code]
            if pending is not None:
                raise ValueError(f"overlapping PI issued DMAs at {ix}")
            if previous_end is not None:
                stop, previous_phase, previous_key, start_pos = previous_end
                if t < stop:
                    raise ValueError("non-monotonic PI issue/complete")
                if t > stop:
                    evidence = [x for x in events[start_pos:ix]
                                if stop < x["abs"] < t and x["event"] in CAUSE_EVENTS]
                    tags = candidates(evidence)
                    if previous_phase == "shared" and phase == "expert":
                        primary = "shared_expert_issue_handoff"
                    elif "ring_slot_occupied" in tags or "expert_region_occupied" in tags:
                        primary = "ring_ownership_confirmed_at_sample"
                    elif "sd_hold" in tags or "sd_service_or_wait" in tags:
                        primary = "sd_hold_observed"
                    elif "route_not_ready" in tags:
                        primary = "route_wait_observed"
                    elif "other_pi_owner" in tags:
                        primary = "pi_busy_race_observed"
                    elif "ring_retirement_transition" in tags:
                        primary = "ring_retirement_consistent"
                    else:
                        primary = "unresolved_scheduler_or_compute"
                    own = [i for i, a in begin.items() if a <= stop < end.get(i, float("inf"))]
                    gaps.append(dict(token=own[-1] if own else "capture_before_token",
                                     start_tick=stop, end_tick=t,
                                     duration_ms=round((t-stop)/TICKS_MS, 6),
                                     previous_phase=previous_phase, previous_load=previous_key,
                                     next_phase=phase, next_load=key,
                                     primary=primary, tags=";".join(tags),
                                     evidence_events=len(evidence)))
            pending = (t, phase, key)
            previous_end = None
        elif code in END:
            phase = END[code]
            if pending is None:
                # Probe starts mid-flight by design.
                continue
            if pending[1:] != (phase, key):
                raise ValueError(f"DMA phase/load mismatch {pending[1:]} {(phase, key)}")
            pending = None
            previous_end = (t, phase, key, ix + 1)
    total = collections.defaultdict(float)
    count = collections.Counter()
    for g in gaps:
        total[g["primary"]] += g["duration_ms"]
        count[g["primary"]] += 1
    summary = {
        "capture": str(log),
        "start_token_ids": list(begin), "end_token_ids": list(end),
        "events": len(events), "gap_count": len(gaps), "dma_left_pending": pending is not None,
        "gap_total_ms": round(sum(total.values()), 6),
        "gaps_by_primary_ms": {k: round(v, 6) for k, v in sorted(total.items())},
        "gaps_by_primary_count": dict(count),
        "warnings": ["PI hardware status not sampled continuously; DMA end stamped in ISR/poll, not at physical edge.",
                     "Evidence tags may overlap; per-gap primary is a candidate, not proven exclusive ownership.",
                     "SD interval may use PI, so non-weight-DMA does not always mean bus idle.",
                     "Only the last two traced tokens have cause events; separate sustained 128/128 timing required."]
    }
    return gaps, summary


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("guest_usb", type=Path)
    pa.add_argument("--output", type=Path, required=True)
    args = pa.parse_args()
    rows, summary = analyze(args.guest_usb)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "CAUSE_INTERVALS.csv").open("w", newline="") as out:
        if rows:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    (args.output / "CAUSE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
