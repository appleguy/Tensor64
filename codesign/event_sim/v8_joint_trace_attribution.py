"""Attribute one instrumented V8 decision on its local Count clock."""

from codesign.tick_e2e.attribution import attribute
from codesign.tick_e2e.event_ir import Event, Graph


CPU_WORK = {"CPU_SETUP", "CPU_ISSUE", "CPU_REDUCE", "CPU_FOLD", "CACHE_WBINV"}
CPU_WAIT = {"CPU_SP_WAIT", "CPU_DMA_WAIT", "CPU_PI_WAIT"}
DEVICE_ENVELOPES = {
    "SP_LAUNCH_TO_OBSERVED_HALT": "sp_core",
    "SP_DMA_IN": "sp_dma",
    "SP_DMA_OUT": "sp_dma",
    "PI_ISSUE_TO_OBSERVED_IDLE": "pi",
}
CONTEXT = {"OP", "PROJECT", "HEAD_SCAN"}
ROLES = ("q", "k", "v", "o", "gate", "up", "down", "head", "native")


def score_receipt(result):
    """Score phase three of a validated TBJT result, if that decision ran."""
    if len(result["phases"]) < 4:
        return None
    phase = result["phases"][3]
    return score_trace(phase["trace"], phase["tcache"], phase["tmeta"],
                       phase_ticks=phase["ticks"])


def score_trace(rows, cache, meta, *, phase_ticks):
    """Score sampled intervals, preserving device completion as an envelope."""
    if (meta["i"] != 3 or meta["hz"] != 46_875_000 or meta["drop"]
            or meta["rows"] != len(rows)):
        raise ValueError("incomplete or foreign joint trace")
    events, observations = [], []
    completion = {}
    context = []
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
            info = completion.setdefault(kind, dict(count=0, done_at_first_poll=0))
            info["count"] += 1
            info["done_at_first_poll"] += row["done"]
        key = str(index)
        events.append(Event(key, kind, (), (rail,), "TBJT Count", service_ref=kind))
        observations.append(dict(event_id=key, resource=rail, kind=signal, start=start, end=end))

    breakdown = attribute(Graph(tuple(events)), observations=observations,
                            window=(0, phase_ticks), clock="tbjt_phase_count")
    for spans in breakdown["resources"].values():
        if any(span["attribution"]["reason"] == "conflicting_or_unknown"
               for span in spans["intervals"]):
            raise ValueError("joint trace CPU work and exposed wait overlap")

    return {
        "sample": breakdown,
        "context": context,
        "cpu_work_ticks": breakdown["resources"].get("cpu", {}).get("ticks", {}).get("work", 0),
        "cpu_exposed_wait_ticks": breakdown["resources"].get("cpu", {}).get("explicit_wait", 0),
        "device_completion_envelopes": completion,
        "overlap_evidence": "CPU work and launch-to-observed-completion envelopes",
        "cache_by_role_landing": [dict(row, role_name=ROLES[row["role"]]) for row in cache],
        "probe": dict(ticks=meta["probe"], repetitions=meta["reps"]),
    }
