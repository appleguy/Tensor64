"""Trace-native Perfetto self-replay overlay using the existing exporter helpers.

Chakra plans use export_plan_and_replay() (strict ID-matched exporter).
Raw x5v6 CSV lacks Chakra plan_node_id; this separate trace view does not
assert a guessed plan identity. Both tracks retain exact CP0 values in args.
"""
import json
from pathlib import Path

from codesign.tensor64_codesign import perfetto

from .resource_replay import ResourceReplay
from .trace import TICKS_HZ, TraceGraph

_MAP = {
    "pi": "pi_dma", "sd": "cartridge", "rsp": "rsp",
    "isr": "cpu_isr", "cache": "cpu", "fence": "cpu",
    "rsp_submit_wait_bound": "rsp", "cpu": "cpu",
    "cpu_stage": "cpu",
}


def export_trace_overlay(graph: TraceGraph, replay: ResourceReplay,
                         destination: str | Path) -> dict:
    origin = graph.records[0].tick
    # Only report matching operation types on both tracks, plus CPU/ISR
    # occupation in SIM, and measured cache/fence/stage in physical.
    measured = [
        {"key": op.ident, "resource_id": _MAP[op.kind],
         "start": op.start-origin, "end": op.end-origin,
         "name": op.kind, "arg": op.arg}
        for op in graph.operations if op.kind in (
            "pi", "sd", "isr", "rsp_submit_wait_bound", "cache", "fence", "cpu_stage"
        ) and op.end >= op.start
    ]
    simulated = [
        {"key": f"sim:{i}", "resource_id": _MAP.get(span.resource, span.resource),
         "start": span.start, "end": span.end,
         "name": span.name, "wait_ticks": span.wait}
        for i, span in enumerate(replay.resource_spans)
        if span.end > span.start
    ]
    events = []
    for pid, name, provenance, intervals in (
        (1, "x5v6 physical CSV (observed)", "MEASURED-PHYS", measured),
        (2, "x5v6 SIM (trace-anchored resource replay)", "SIM_SELF_REPLAY",
         simulated),
    ):
        event_tid, resource_tid, lane_tid = perfetto._thread_layout(intervals)
        events.append(perfetto._process_metadata(pid, name, provenance))
        events.extend(perfetto._track_metadata(pid, lane_tid))
        for op in intervals:
            events.append({
                "ph": "X", "pid": pid, "tid": event_tid[op["key"]],
                "cat": "tensor64.event_sim", "name": op["name"],
                "ts": perfetto._ticks_to_us(op["start"], TICKS_HZ),
                "dur": perfetto._ticks_to_us(op["end"]-op["start"], TICKS_HZ),
                "args": {"provenance": provenance,
                         "start_cp0_relative": op["start"],
                         "end_cp0_relative": op["end"],
                         "capture": graph.source, "mode": "self-replay",
                         **({"wait_ticks": op["wait_ticks"]} if "wait_ticks" in op else {})},
            })
        events.extend(perfetto._active_operation_counters(
            intervals, pid=pid, resource_tid=resource_tid,
            ticks_per_second=TICKS_HZ, provenance=provenance))
    events.sort(key=lambda ev: (-1 if ev["ph"] == "M" else ev.get("ts", 0),
                  ev.get("pid", 0), ev.get("tid", 0), ev.get("name", "")))
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(events, separators=(",", ":"))+"\n", encoding="utf8")
    return {"measured_intervals": len(measured),
            "sim_intervals": len(simulated), "events": len(events),
            "mode": "self-replay, not policy prediction"}
