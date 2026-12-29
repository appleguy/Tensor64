"""Separate physical phase timing from Ares cache observations for v6 TBDL."""

import argparse
import csv
import json
from pathlib import Path


RAILS = ("select", "sd", "cache", "arm", "pi", "join", "restore")
DEMAND = {
    "select": "sd_calls",
    "sd": "sd_bytes",
    "cache": "pi_bytes",
    "arm": "calls",
    "pi": "pi_bytes",
    "join": "calls",
    "restore": "calls",
}


def load_capture(path):
    return from_capture(json.loads(path.read_text()), str(path))


def from_capture(capture, source):
    """Accept a validated capture or the same data embedded in the paired score."""
    result = capture["result"]
    ids = result["ids"]
    if (not result["physical"] or not ids["stop"] or
            result["terminal"] != "TBDL,END,prompt=23,steps=3,stop=1,bad=0,drain=1,release=1"):
        raise ValueError(f"{source}: expected validated TBDL STOP capture")
    phases = [physical_phase(p) for p in result["phases"]]
    if len(phases) != 2 + ids["steps"]:
        raise ValueError(f"{source}: incomplete phase sequence")
    if [p["i"] for p in phases] != list(range(len(phases))):
        raise ValueError(f"{source}: unordered phase sequence")
    rom = capture.get("rom_zhash", result.get("rom_zhash"))
    if not rom or result.get("rom_zhash", rom) != rom:
        raise ValueError("missing or inconsistent ROM identity")
    return {
        "capture": source,
        "hz": result["hz"],
        "rom": rom,
        "offset": result["offset"],
        "prefill_output": ids["prefill"],
        "stop": ids["stop"],
        "total_ticks": ids["total"],
        "phases": phases,
    }


def physical_phase(phase):
    rails = {key: phase["rail"][key] for key in RAILS}
    operators = phase["operators"]
    if any(not 0 <= op["reader"] <= op["wall"] for op in operators.values()) or min(rails.values()) < 0:
        raise ValueError(f"phase {phase['i']}: invalid nested operator or rail time")
    if phase["ticks"] != sum(op["wall"] for op in operators.values()):
        raise ValueError(f"phase {phase['i']}: operator windows do not partition wall")
    outside = sum(op["wall"] - op["reader"] for op in operators.values())
    reader_other = phase["ticks"] - outside - sum(rails.values())
    if reader_other < 0 or outside < 0:
        raise ValueError(f"phase {phase['i']}: rails exceed reader budget")
    return {
        "i": phase["i"],
        "input": phase.get("input"),
        "output": phase.get("output"),
        "wall": phase["ticks"],
        "ticks": dict(rails, reader_other=reader_other, outside_reader=outside),
        "demand": {key: phase[key] for key in sorted(set(DEMAND.values()))},
        "nested": {key: phase[key] for key in ("operators", "atpi", "rpi", "xpi", "dcache", "imem_end", "ring")
                   if key in phase},
    }


def forecast(anchor, demand):
    """Baseline-only sensitivity for a known phase's demand in Count ticks."""
    predicted = {}
    for rail, key in DEMAND.items():
        if not anchor["demand"][key]:
            raise ValueError(f"no first-decision price for {rail}")
        predicted[rail] = round(anchor["ticks"][rail] * demand[key] / anchor["demand"][key])
    for key in ("reader_other", "outside_reader"):
        predicted[key] = anchor["ticks"][key]
    return predicted


def rolling_pi_forecast(anchor, phase):
    """Price exposed PI with the rolling stream's own byte denominator."""
    rolling_wait = anchor["nested"]["rpi"]["wait"]
    anchor_rolling = anchor["nested"]["ring"]["bytes"]
    next_rolling = phase["nested"]["ring"]["bytes"]
    other_wait = anchor["ticks"]["pi"] - rolling_wait
    anchor_other = anchor["demand"]["pi_bytes"] - anchor_rolling
    next_other = phase["demand"]["pi_bytes"] - next_rolling
    if min(rolling_wait, other_wait, next_rolling, next_other) < 0 or min(anchor_rolling, anchor_other) <= 0:
        raise ValueError("rolling PI counts do not fit the physical phase")
    return round(rolling_wait * next_rolling / anchor_rolling + other_wait * next_other / anchor_other)


def compare(baseline, selected):
    """Predict the matched alternate from the baseline first decision only."""
    if (baseline["hz"], baseline["prefill_output"]) != (selected["hz"], selected["prefill_output"]):
        raise ValueError("different clocks or prefill outputs")
    if baseline["offset"] == selected["offset"] or baseline["rom"] == selected["rom"]:
        raise ValueError("expected distinct links and placements")
    anchor = baseline["phases"][2]
    rows = []
    for left, right in zip(baseline["phases"], selected["phases"], strict=True):
        if any(left[key] != right[key] for key in ("i", "input", "output", "demand")):
            raise ValueError(f"phase {left['i']}: unmatched tokens or traffic")
        predicted = forecast(anchor, right["demand"]) if left["i"] >= 2 else None
        split = dict(predicted, pi=rolling_pi_forecast(anchor, right)) if predicted else None
        rows.append({
            "i": left["i"],
            "physical_delta_ticks": {key: right["ticks"][key] - value for key, value in left["ticks"].items()},
            "aggregate_forecast_ticks": predicted,
            "rolling_split_forecast_ticks": split,
            "rolling_split_wall_residual_ticks": right["wall"] - sum(split.values()) if split else None,
            "forecast_wall_residual_ticks": right["wall"] - sum(predicted.values()) if predicted else None,
        })
    return {
        "whole_guest_delta_ticks": selected["total_ticks"] - baseline["total_ticks"],
        "phase_comparisons": rows,
    }


def ares_cache(path):
    """Sample-bounded hardware-independent cache evidence in Ares clocks."""
    first = last = None
    flush_hits = dirty_hits = dirty_bytes = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["event"] == "pc":
                sample = (int(row["clock"]), *(int(row[key], 16) for key in ("a", "b", "c")))
                if first is None:
                    first = sample
                last = sample
            elif row["event"] == "flush_hit":
                dirty = int(row["b"], 16)
                flush_hits += 1
                dirty_hits += bool(dirty)
                dirty_bytes += dirty.bit_count()
    if first is None or last[0] <= first[0] or any(x < y for x, y in zip(last, first)):
        raise ValueError(f"{path}: missing or invalid sampled counters")
    clock, dfill, writeback, ifill = (x - y for x, y in zip(last, first))
    return {
        "trace": str(path),
        "sample_clock_hz": 187_500_000,
        "sample_clock_span": clock,
        "d_fills": dfill,
        "writebacks": writeback,
        "i_fills": ifill,
        "flush_hit_hooks_observed": bool(flush_hits),
        "explicit_flush_hits": flush_hits,
        "explicit_dirty_flush_hits": dirty_hits,
        "explicit_dirty_bytes": dirty_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="raw capture, or paired domain score when used alone")
    parser.add_argument("alternate", type=Path, nargs="?")
    parser.add_argument("--ares", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.alternate:
        baseline, alternate = (load_capture(path) for path in (args.baseline, args.alternate))
    else:
        score = json.loads(args.baseline.read_text())
        def arm(name):
            capture, = score[name]["captures"].values()
            return from_capture(capture, f"{args.baseline}#{name}")
        baseline, alternate = arm("baseline"), arm("selected")
    print(json.dumps({
        "physical_count_ticks": [baseline, alternate],
        "matched_physical": compare(baseline, alternate),
        "ares_cache_observations": [ares_cache(path) for path in args.ares],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

# tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
