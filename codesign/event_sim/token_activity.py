"""Resolve work, idle and unlocated spans without changing the replay clock.

All times are half-open CP0 Count intervals. Busy means the work named in
the lane, not productive instructions or per-clock electrical utilization.
An idle interval need not admit another legal request.
"""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path

from .token_occupancy import disjoint, gaps, intersect, length, measure, spans, union


def checked(rows, wall):
    rows = list(rows)
    if any(not (isfinite(a) and isfinite(b) and 0 <= a <= b <= wall) for a, b in rows):
        raise ValueError("invalid activity bounds")
    return union(rows)


def summarize(rows):
    longest = max(rows, key=lambda ab: ab[1]-ab[0], default=None)
    return dict(ticks=length(rows), count=len(rows), longest=longest)


def track(label, basis, wall, busy, possible):
    """Busy must be supported. Possible is the full set where work could occur."""
    if not (isfinite(wall) and wall > 0):
        raise ValueError("invalid wall")
    busy, possible = checked(busy, wall), checked(possible, wall)
    if intersect(busy, possible) != busy:
        raise ValueError(f"{label} outside ownership")
    idle = gaps(possible, 0, wall)
    unknown = intersect(possible, gaps(busy, 0, wall))
    if disjoint(busy + idle + unknown) != [(0, wall)]:
        raise ValueError("lost wall time")
    states = dict(busy=busy, idle=idle, unknown=unknown)
    return dict(label=label, basis=basis, **states,
                stats={k: summarize(v) for k, v in states.items()})


def queue(kinds):
    """Combine outstanding jobs from publication end through raw completion.

    The queue can be nonempty during a gap between jobs. The host can see
    release later than this end. Neither gap nor observation is DAT work.
    """
    published = {}
    for p in kinds["early_publish"] + kinds["demand_publish"]:
        size = sum(n for _, n in p["ring_cuts"])
        first = p["tail"] - size
        if not 0 < size <= 63 or not 0 <= first - p["head"] <= 63-size:
            raise ValueError("bad list size or head")
        for slot, n in p["ring_cuts"]:
            if slot != first % 64 or not 0 < n <= 64-slot:
                raise ValueError("incorrect modulo slot")
            for job in range(first, first+n):
                if job in published:
                    raise ValueError("duplicate job")
                published[job] = p["end"]
            first += n
    jobs = sorted(kinds["sd_service"]+kinds["sd_job_envelope"], key=lambda e:e["job"])
    out = []
    for j in jobs:
        start = published.pop(j["job"], None)
        if start is None or start > j["start"] or j["ring_slot"] != j["job"] % 64:
            raise ValueError("unreleased or misnumbered service")
        if out and j["start"] < out[-1][1]:
            raise ValueError("overlapping card jobs")
        out.append((start, j["end"]))
    if published:
        raise ValueError("unfinished jobs")
    return union(out)


def inspect(run, expert, head):
    audit = measure(run)
    wall = run["wall"]
    kinds = defaultdict(list)
    for e in run["events"]:
        kinds[e["kind"]].append(e)

    def times(*names):
        return union(ab for name in names for ab in spans(kinds[name]))

    def within(which, envelope, rows):
        rows = checked(rows, wall)
        if intersect(envelope, rows) != rows:
            raise ValueError(which+" outside owner")
        return rows

    lanes = {}
    residual = times("unassigned_fixed_envelope")

    def add(key, label, note, known, possible=None):
        possible = known if possible is None else possible
        if intersect(union(known), residual):
            raise ValueError("unassigned residual charged")
        lanes[key] = track(label, note, wall, known, possible+residual)

    body = times("body")
    exp = times("expert_consumer", "expert_gate")
    projection = times("head_consumer")
    work = disjoint(exp+projection)
    add("consumer", "Consumer windows",
        "Expert bands and gates, plus projection bands. CPU, RSP and SP DMA may overlap here.", work)
    for key in ("cpu", "rsp", "sp_dma"):
        scheduled = within(key, body, spans(e for e in kinds["body_occupancy"]
                                           if e["resource"] == key))
        extra = within(key, exp, expert[key]) + within(key, projection, head[key])
        if key == "cpu":
            # A known reservation is distinct from active CPU instructions.
            host = times("early_publish", "early_head", "demand_publish", "demand_head",
                         "pi_table_lookup", "chooser", "match_remap", "depth_adapter_fee",
                         "head_vector_prep", "head_merge")
            known = scheduled + host + extra
            add(key, "CPU scheduled",
                "Body CPU reservations, chooser, matching, queue operations, head prep and merge. "
                "Other host time may include spinning. CPU instruction duty is unresolved.",
                known, gaps(body, 0, wall)+scheduled)
        elif key == "rsp":
            add(key, "RSP scheduled",
                "Body RSP reservations. Within expert and projection windows vector duty is unknown.",
                scheduled+extra, scheduled+work)
        else:
            add(key, "SP DMA",
                "Inner SP transfers have no edge times. Body, expert, projection and preload are unresolved.",
                scheduled+extra, body+work+times("head_kernel", "head_activation"))
    pi = disjoint(spans(kinds["pi"]))
    explicit = [p for p in kinds["pi"] if "wire_end" in p]
    service = disjoint((p["wire_start"],p["wire_end"]) for p in explicit)
    postwire = disjoint((p["wire_end"],p["end"]) for p in explicit)
    if checked(expert["pi_wire"], wall) != intersect(service, exp):
        raise ValueError("expert overlap does not reconcile")
    # Both head captures must have reported BUSY for the same fragment.
    support = {(p["launch_hi"], p["join_start"]) for p in kinds["pi"] if "len_lo" in p}
    if any(tuple(ab) not in support for ab in head["pi_wire"]):
        raise ValueError("head service not aligned to a launch and join")
    floor = disjoint(service + [tuple(x) for x in head["pi_wire"]])
    ceiling = service + [(e.get("len_lo", e["start"]), e["end"])
                         for e in kinds["pi"] if "wire_end" not in e]
    add("pi_reserved", "PI reserved", "Launch entry through software join, including any delayed check.", pi)
    add("pi_wire", "PI service",
        "Modeled body and expert service plus a common head DMA-busy floor. "
        "Exact bus cycles and the remaining head and embedding transfers are unresolved.",
        floor, within("PI service", pi, ceiling))

    queued = queue(kinds)
    demand = times("sd_service")
    early = times("sd_job_envelope")
    add("sd_queue", "SD outstanding", "At least one published job through raw completion. "
        "Includes inter-job gaps. CPU observation may follow.", queued)
    add("sd_dat", "SD data engine", "Modeled demand DAT intervals only. Initial eight jobs per layer "
        "have completion times but unresolved starts. No direct DAT trace of this token.",
        demand, within("SD work", queued, demand+early))
    if length(pi) != audit["pi_reserved"] or length(postwire) != audit["pi_after_service"]:
        raise ValueError("reservation cost mismatch")
    summary = dict(jobs=audit["sd_jobs"], bytes=audit["sd_bytes"],
                   wasted=audit["unused_early_bytes"], demand_jobs=len(kinds["sd_service"]),
                   early_jobs=len(kinds["sd_job_envelope"]), pi_bytes=audit["pi_bytes"],
                   head_lower_spans=len(head["pi_wire"]), head_lower_ticks=length(head["pi_wire"]),
                   held_after_service=length(postwire), held_during_compute=length(intersect(postwire,work)),
                   simultaneous_dat_pi=length(intersect(demand, floor)),
                   simultaneous_queue_reserved=length(intersect(queued, pi)),
                   unresolved_residual=length(residual))
    return dict(wall=wall, resources=lanes, evidence=summary, pi_held=postwire)


def analyze(timeline, expert, head):
    hz = timeline["clock_hz"]
    if hz != head["basis"]["clock_hz"]:
        raise ValueError("incompatible clocks")
    runs, metrics = {}, {}
    for name, run in timeline["runs"].items():
        data = inspect(run, expert["runs"][name], head["runs"][name])
        runs[name] = data
        for key, lane in data["resources"].items():
            for state, values in lane["stats"].items():
                start, end = values["longest"] or (0,0)
                stem = f"{name}_{key}_{state}"
                metrics[stem+"_ms"] = values["ticks"]*1000/hz
                metrics[stem+"_runs"] = values["count"]
                metrics[stem+"_max_ms"] = (end-start)*1000/hz
        for key, val in data["evidence"].items():
            metrics[name+"_"+key] = val
    return dict(clock_hz=hz, runs=runs, metrics=metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("timeline", "expert", "head", "metrics"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = analyze(*(json.loads(f.read_bytes()) for f in (args.timeline,args.expert,args.head)))
    args.metrics.write_text(json.dumps(result["metrics"], indent=2)+"\n")
    print(json.dumps(result, separators=(",",":"), allow_nan=False))


if __name__ == "__main__":
    main()
