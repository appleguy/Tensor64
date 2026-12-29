"""Attribute one instrumented V8 decision on its local Count clock."""

from collections import defaultdict

from codesign.tick_e2e.attribution import attribute
from codesign.tick_e2e.event_ir import Event, Graph


CPU_WORK = {"CPU_SETUP", "CPU_ISSUE", "CPU_REDUCE", "CPU_FOLD", "CACHE_WBINV"}
CPU_WAIT = {"CPU_SP_WAIT", "CPU_DMA_WAIT", "CPU_PI_WAIT"}
WAIT_FOR = {
    "CPU_SP_WAIT": {"SP_LAUNCH_TO_OBSERVED_HALT"},
    "CPU_DMA_WAIT": {"SP_DMA_IN", "SP_DMA_OUT"},
    "CPU_PI_WAIT": {"PI_ISSUE_TO_OBSERVED_IDLE"},
}
DEVICE_ENVELOPES = {
    "SP_LAUNCH_TO_OBSERVED_HALT": "sp_core",
    "SP_DMA_IN": "sp_dma",
    "SP_DMA_OUT": "sp_dma",
    "PI_ISSUE_TO_OBSERVED_IDLE": "pi",
}
CONTEXT = {"OP", "PROJECT", "HEAD_SCAN"}
ROLES = ("q", "k", "v", "o", "gate", "up", "down", "head", "native")
WAIT_IDENTITY = ("role", "layer", "job", "part", "slot", "bytes", "end", "done")


def score_receipt(result):
    """Score phase three of a validated TBJT result, if that decision ran."""
    if len(result["phases"]) < 4:
        return None
    phase = result["phases"][3]
    score = score_trace(phase["trace"], phase["tcache"], phase["tmeta"],
                        phase_ticks=phase["ticks"])
    score["phases"] = [phase_ledger(p) for p in result["phases"]]
    score["operator_sample"] = operator_sample(phase, score)
    return score


def phase_ledger(phase):
    """Keep aggregate scopes nested and never infer rail occupancy from totals."""
    operators = {}
    for name, op in phase["operators"].items():
        residual = op["reader"] - op["rail"] - op["copy"]
        if residual < 0 or not 0 <= op["reader"] <= op["wall"]:
            raise ValueError(f"invalid nested operator clocks: {name}")
        operators[name] = dict(op, reader_other_ticks=residual,
                               outside_reader_ticks=op["wall"] - op["reader"])
    if (sum(op["wall"] for op in operators.values()) != phase["ticks"]
            or sum(op["rail"] for op in operators.values()) != sum(phase["rail"].values())):
        raise ValueError("phase clock partition does not close")
    return dict(i=phase["i"], input=phase.get("input"), output=phase.get("output"),
                wall_ticks=phase["ticks"], sd_bytes=phase["sd_bytes"], pi_bytes=phase["pi_bytes"],
                operators=operators, reader_rail_ticks=phase["rail"])


def operator_sample(phase, score):
    """Intersect sampled observations with each exclusive operator window."""
    names = tuple(phase["operators"])
    resources = score["sample"]["resources"]
    output = {name: {
        rail: dict.fromkeys(data["ticks"], 0) for rail, data in resources.items()
    } for name in names}
    for owner in score["context"]:
        if owner["kind"] != "OP":
            continue
        for rail, data in resources.items():
            ticks = output[names[owner["role"]]][rail]
            for cell in data["intervals"]:
                duration = min(owner["end"], cell["end"]) - max(owner["start"], cell["start"])
                if duration > 0:
                    ticks[cell["attribution"]["state"]] += duration
    for name, rails in output.items():
        if any(sum(ticks.values()) != phase["operators"][name]["wall"] for ticks in rails.values()):
            raise ValueError(f"sample does not partition operator: {name}")
    return output


def observed_union(observations):
    """Union CPU annotations and device envelopes without double counting."""
    total = end = 0
    for start, stop in sorted((row["start"], row["end"]) for row in observations):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def score_trace(rows, cache, meta, *, phase_ticks):
    """Score sampled intervals, preserving device completion as an envelope."""
    if (meta["i"] != 3 or meta["hz"] != 46_875_000 or meta["drop"]
            or meta["rows"] != len(rows)):
        raise ValueError("incomplete or foreign joint trace")
    events, observations = [], []
    completion = {}
    wait_predecessors = {}
    context = []
    candidates = defaultdict(list)
    for index, row in enumerate(rows):
        if row["kind"] in DEVICE_ENVELOPES:
            identity = tuple(row[key] for key in WAIT_IDENTITY)
            candidates[row["kind"], identity].append(index)
    paired = set()
    for index, row in enumerate(rows):
        start, end, kind = row["start"], row["end"], row["kind"]
        if row["i"] != meta["i"] or not 0 <= start <= end <= phase_ticks:
            raise ValueError("joint trace interval outside the captured decision")
        if kind in CONTEXT:
            context.append(row)
            continue
        if kind in CPU_WORK:
            rail, signal = "cpu", "work"
        elif kind in CPU_WAIT:
            rail, signal = "cpu", "wait"
        else:
            try:
                rail = DEVICE_ENVELOPES[kind]
            except KeyError as exc:
                raise ValueError(f"unknown joint trace kind {kind}") from exc
            signal = "work"
            info = completion.setdefault(
                kind, dict(count=0, done_at_first_poll=0,
                           first_poll_done_envelope_ticks=0,
                           first_poll_busy_envelope_ticks=0))
            info["count"] += 1
            info["done_at_first_poll"] += row["done"]
            bucket = ("first_poll_done_envelope_ticks" if row["done"]
                      else "first_poll_busy_envelope_ticks")
            info[bucket] += end - start
        key = str(index)
        pred = None
        if kind in CPU_WAIT:
            identity = tuple(row[key] for key in WAIT_IDENTITY)
            matches = [i for expected in WAIT_FOR[kind] for i in candidates[expected, identity]
                       if rows[i]["start"] <= start]
            if len(matches) != 1 or matches[0] in paired:
                raise ValueError("TBJT wait has no unique device predecessor")
            device_index, = matches
            device = rows[device_index]
            paired.add(device_index)
            pred = str(device_index)
            wait_predecessors[key] = dict(predecessor=pred, device=device["kind"],
                                          start=start, end=end, role=ROLES[row["role"]],
                                          layer=row["layer"], job=row["job"], part=row["part"],
                                          slot=row["slot"], done_at_first_poll=bool(row["done"]))
        events.append(Event(key, kind, (pred,) if pred else (), (rail,), "TBJT Count",
                            service_ref=kind))
        observations.append(dict(event_id=key, resource=rail, kind=signal, start=start, end=end,
                                 predecessor=pred, cause=device["kind"] if pred else None))

    # SD has phase totals in the receipt, but no timestamped rail observations.
    events.append(Event("sd.unobserved", "sd_unobserved", (), ("sd",), "TBJT Count",
                        service_ref="sd_unobserved"))
    breakdown = attribute(Graph(tuple(events)), observations=observations,
                            window=(0, phase_ticks), clock="tbjt_phase_count")
    for spans in breakdown["resources"].values():
        if any(span["attribution"]["reason"] == "conflicting_or_unknown"
               for span in spans["intervals"]):
            raise ValueError("joint trace CPU work and exposed wait overlap")

    annotated = observed_union(observations)
    return {
        "sample": breakdown,
        "context": context,
        "cpu_work_ticks": breakdown["resources"].get("cpu", {}).get("ticks", {}).get("work", 0),
        "cpu_exposed_wait_ticks": breakdown["resources"].get("cpu", {}).get("explicit_wait", 0),
        "wait_predecessors": wait_predecessors,
        "annotation_union_ticks": annotated,
        "unannotated_ticks": phase_ticks - annotated,
        "device_completion_envelopes": completion,
        "overlap_evidence": "CPU work and launch-to-observed-completion envelopes",
        "cache_by_role_landing": [dict(row, role_name=ROLES[row["role"]]) for row in cache],
        "probe": dict(ticks=meta["probe"], repetitions=meta["reps"]),
    }
