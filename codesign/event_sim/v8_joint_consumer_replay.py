"""Replay TBJT sampled CPU-visible projection dependencies on virtual clocks."""

import argparse
from collections import Counter
import json
from pathlib import Path

from codesign.event_sim.v8_joint_trace_attribution import ROLES
from codesign.event_sim.v8_tbrf_placement import HALF_LAYERS


def template(interval, cpu, *, exclude=None):
    """Keep the sample's order and the actual producer reason for each wait."""
    start, end = interval["start"], interval["end"]
    sections = [(start, end)]
    if exclude is not None:
        if not start <= exclude["start"] <= exclude["end"] <= end:
            raise ValueError("scan falls outside its projection")
        sections = [(start, exclude["start"]), (exclude["end"], end)]
    spans = []
    tick = 0
    for first, last in sections:
        for row in cpu:
            left, right = max(first, row["start"]), min(last, row["end"])
            if left >= right:
                continue
            attribution = row["attribution"]
            sources = attribution["causes"]
            reason = sources[0] if sources else attribution["state"]
            spans.append(dict(start=tick, end=tick + right - left,
                              reason=reason, sample_start=left, sample_end=right,
                              sample_predecessor=attribution["predecessor"]))
            tick += right - left
    if tick != sum(last - first for first, last in sections):
        raise ValueError("CPU sample does not cover the template")
    return dict(sample=interval, ticks=tick, spans=spans)


def replay(score):
    trace = score["trace"]
    phase = trace["phases"][3]
    operators = phase["operators"]
    cpu = trace["sample"]["resources"]["cpu"]["intervals"]
    scan, = (row for row in trace["context"] if row["kind"] == "HEAD_SCAN")
    templates = {"head_scan": template(scan, cpu)}
    for row in trace["context"]:
        if row["kind"] != "PROJECT":
            continue
        role = ROLES[row["role"]]
        if role == "down":
            role = "down_half" if row["layer"] in HALF_LAYERS else "down_q4"
        if role in templates:
            raise ValueError(f"ambiguous projection sample: {role}")
        templates[role] = template(row, cpu, exclude=scan if role == "head" else None)

    calls, octets = Counter(), Counter()
    for row in trace["cache_by_role_landing"]:
        calls[row["role_name"]] += row["calls"]
        octets[row["role_name"]] += row["bytes"]
    layers, remainder = divmod(calls["q"], 12)
    if remainder or (calls["k"], calls["v"], calls["o"]) != (4*layers, 4*layers, 12*layers):
        raise ValueError("attention demand does not match the executable order")
    batches, remainder = divmod(calls["down"], 12)
    if remainder or (calls["gate"], calls["up"]) != (8*batches, 8*batches):
        raise ValueError("expert demand does not match the executable order")
    half, remainder = divmod(octets["down"] - 37*512*calls["down"], (53-37)*512)
    if remainder or not 0 <= half <= calls["down"]:
        raise ValueError("down sector geometry does not close")
    if (calls["head"], octets["head"]) != (308, 307*65536 + 45568):
        raise ValueError("head demand does not match the executable order")
    # The 39 ordered scans include the terminal partial strip. Leave its
    # projection unpriced because the sample only covers a full packet.
    sequences = {
        "attention": ((["q"]*12 + ["k"]*4 + ["v"]*4 + ["o"]*12)*layers),
        "gate": ["gate", "up"]*(8*batches),
        "head": (["head"]*8 + ["head_scan"])*38 + ["head"]*3 + ["head_scan"],
    }
    # No physical cross-shape visitation order is asserted in this replay.
    sequences["down"] = ["down_half"]*half + ["down_q4"]*(calls["down"]-half)

    windows = {name: [] for name in operators}
    names = tuple(operators)
    cursor = 0
    for row in sorted((r for r in trace["context"] if r["kind"] == "OP"),
                      key=lambda r: r["start"]):
        if row["start"] != cursor:
            raise ValueError("measured operator windows do not partition the phase")
        cursor = row["end"]
        windows[names[row["role"]]].append([row["start"], row["end"]])
    if cursor != phase["wall_ticks"]:
        raise ValueError("measured operator coverage does not close")

    budgets = {}
    for name, measured in operators.items():
        outside = measured["outside_reader_ticks"]
        queue, reason_ticks = [], Counter()
        tick = 0
        for role in sequences.get(name, ()):
            sample = templates[role]
            queue.append(dict(role=role, start=tick, end=tick + sample["ticks"]))
            tick += sample["ticks"]
            for span in sample["spans"]:
                reason_ticks[span["reason"]] += span["end"] - span["start"]
        if sum(end-start for start, end in windows[name]) != measured["wall"]:
            raise ValueError(f"measured operator wall does not close: {name}")
        labeled = tick - reason_ticks["unknown"]
        budgets[name] = dict(
            observed_windows=windows[name], measured_outside_reader_ticks=outside,
            model_spans=queue, modeled_reason_ticks=dict(reason_ticks),
            model_ticks=tick, measured_minus_model_ticks=outside-tick,
            measured_minus_labeled_model_ticks=outside-labeled)
    return dict(
        decision=dict(input=phase["input"], output=phase["output"]),
        source_clock=trace["sample"]["clock"], model_clock="virtual_operator_count_ticks",
        hz=score["traced"]["hz"], templates=templates, operators=budgets,
        unpriced=["head tail projection", "unsampled native and CPU paths",
                  "shape-specific and layer-specific variation beyond sampled packets",
                  "individual reader locations inside operator windows"])


def perfetto(score, model):
    """Keep measured, modeled and template tracks on distinct origins."""
    events = []
    micros = 1_000_000 / model["hz"]
    reasons = {
        "work": "CPU annotated work",
        "unknown": "Unclassified",
        "SP_DMA_IN": "CPU waits for SP input DMA",
        "SP_DMA_OUT": "CPU waits for SP output DMA",
        "SP_LAUNCH_TO_OBSERVED_HALT": "CPU waits for SP HALT",
        "PI_ISSUE_TO_OBSERVED_IDLE": "CPU waits for PI idle",
    }

    def thread(pid, tid, name):
        events.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args=dict(name=name)))

    def emit(pid, tid, name, start, end, **args):
        if end > start:
            events.append(dict(ph="X", pid=pid, tid=tid, name=name,
                               ts=start*micros, dur=(end-start)*micros, args=args))

    for pid, name in enumerate(("Measured TBJT Count", "Inferred operator clocks",
                                "Inferred dependency templates"), 1):
        events.append(dict(ph="M", name="process_name", pid=pid, args=dict(name=name)))
    thread(1, 0, "Measured operator windows")
    for name, data in model["operators"].items():
        for start, end in data["observed_windows"]:
            emit(1, 0, name, start, end)
    sample = score["trace"]["sample"]
    for tid, (resource, data) in enumerate(sample["resources"].items(), 1):
        thread(1, tid, f"Measured {resource} sample")
        for cell in data["intervals"]:
            attr = cell["attribution"]
            kind = attr["state"]
            if kind == "blocked":
                name = reasons[attr["causes"][0]]
            elif kind == "work" and resource != "cpu":
                name = f"{resource} launch to observed completion"
            else:
                name = reasons.get(kind, kind)
            emit(1, tid, name, cell["start"], cell["end"], predecessor=attr["predecessor"])

    # This spacing deliberately prevents alignment with any physical event.
    model_origin = sample["wall"] + model["hz"] // 10
    for tid, (name, data) in enumerate(model["operators"].items(), 1):
        if not data["model_spans"]:
            continue
        thread(2, tid, f"Inferred {name} projection replay")
        thread(2, tid + 20, f"Measured {name} outside-reader budget (duration only)")
        for span in data["model_spans"]:
            emit(2, tid, span["role"], model_origin + span["start"], model_origin + span["end"])
        emit(2, tid + 20, "Budget, no physical position implied", model_origin,
             model_origin + data["measured_outside_reader_ticks"])

    origin = model_origin + max(d["model_ticks"] for d in model["operators"].values())
    origin += model["hz"] // 10
    for tid, (role, data) in enumerate(model["templates"].items(), 1):
        thread(3, tid, f"Inferred {role} dependency template")
        for span in data["spans"]:
            emit(3, tid, reasons.get(span["reason"], span["reason"]),
                 origin + span["start"], origin + span["end"],
                 source_count_start=span["sample_start"], source_count_end=span["sample_end"],
                 sampled_predecessor=span["sample_predecessor"])
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perfetto", type=Path)
    args = parser.parse_args()
    score = json.loads(args.score.read_text())
    result = replay(score)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.perfetto:
        args.perfetto.write_text(json.dumps(perfetto(score, result), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
