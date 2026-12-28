"""Occupancy of a linked V6 token. PI leases are not wire times or credit.

Supply the *-matched-traces.json from the linked token search. For a held PI
interval, inspect only the immediately following transfer in program order.
Classify the state at wire completion using the last previously observed HEAD.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path

from .token_occupancy import disjoint, gaps, intersect, length, spans, union
from .v6_schedule import MS


def stats(intervals):
    spans_ = union(intervals)
    longest = max(spans_, key=lambda v:v[1]-v[0], default=(0,0))
    return dict(ms=length(spans_)*MS, runs=len(spans_), longest_ms=(longest[1]-longest[0])*MS,
                start_ms=longest[0]*MS)


def next_state(p, nxt, users):
    """The next destination can still belong to a previously issued band.

    Having a source and slot at an instant does not prove a CPU launch,
    dependency, or a profitable earlier join. Check readiness before issue.
    """
    if nxt is None or nxt.get("layer") != p["layer"] or "rank" not in nxt:
        return "boundary"
    if nxt["head_required"] > p["head"]:
        return "needs_observation"
    at = p["wire_end"]
    prev = users.get((p["layer"],nxt["slot"]))
    if prev is not None and prev["band"]!=nxt["band"] and at<prev["end"]:
        return "slot_held"
    return "source_and_slot"


def service_rates(transfers):
    """Model prices only. Do not infer a bus frequency from a late join."""
    groups = defaultdict(list)
    for p in transfers:
        size = p.get("wire_bytes", p["bytes"])
        ticks = p["wire_end"] - p["wire_start"]
        if ticks <= 0 or size <= 0:
            raise ValueError("positive PI payload and duration required")
        group = "expert" if "rank" in p else "body"
        bucket = next((n for n in (16, 50, 100) if size <= n * 1024), "larger")
        groups[group, bucket].append((size, ticks))
    result = {}
    for (group, bucket), samples in groups.items():
        size = sum(b for b, _ in samples)
        elapsed = sum(t for _, t in samples) * MS
        rates = sorted(b / (t * MS * 1000) for b, t in samples)
        result[f"{group}_{bucket}"] = dict(
            transfers=len(samples), payload_bytes=size, service_ms=elapsed,
            MBps=size / (elapsed * 1000), min_MBps=rates[0],
            median_MBps=(rates[(len(rates)-1)//2] + rates[len(rates)//2]) / 2)
    return result


def inspect(run):
    wall = run["wall"]
    rows = defaultdict(list)
    for e in run["events"]:
        rows[e["kind"]].append(e)
    if sum(run["wall_terms"].values())!=wall:
        raise ValueError("unbalanced elapsed clock")
    pi = sorted(rows["pi"], key=lambda p: p["start"])
    occupied = disjoint(spans(pi))
    resolved = [p for p in pi if "wire_end" in p]
    if any(not p["start"]<=p["wire_start"]<=p["wire_end"]<=p["end"] for p in resolved):
        raise ValueError("wire outside PI reservation")
    wire = disjoint((p["wire_start"],p["wire_end"]) for p in resolved)
    held = disjoint((p["wire_end"],p["end"]) for p in resolved)
    setup = disjoint((p["start"],p["wire_start"]) for p in resolved)
    unresolved = disjoint(spans(p for p in pi if "wire_end" not in p))
    unlocated = union(spans(rows["remaining_fixed_host_envelope"]+rows["embedding"]))
    unreserved = gaps(occupied,0,wall)
    idle = gaps(union(occupied+unlocated),0,wall)
    if length(idle)+length(unlocated)!=length(unreserved):
        raise ValueError("unlocated work overlaps a known reservation")
    if disjoint(wire+held+setup+unresolved+unreserved)!=[(0,wall)]:
        raise ValueError("incomplete PI states")
    exp = disjoint(spans(rows["expert_consumer"]+rows["expert_gate"]))
    body = union(spans(rows["body"]))
    head = union(spans(rows["packet_head"]))
    sd = disjoint(spans(rows["sd_service"]+rows["sd_job_envelope"]))
    consumers = {(u["layer"],u["band"]):u for u in rows["expert_consumer"]}
    users, states = {}, defaultdict(list)
    demand = [p for p in pi if "rank" in p]
    for i,p in enumerate(demand):
        users[p["layer"],p["slot"]] = consumers[p["layer"],p["band"]]
        if p["wire_end"]<p["end"]:
            nxt = demand[i+1] if i+1<len(demand) else None
            state = next_state(p, nxt, users)
            interval = (p["wire_end"], p["end"])
            states[state].append(interval)
            if state == "source_and_slot" and p["band"] == nxt["band"]:
                states["same_band"].append(interval)
    actors = defaultdict(list)
    for e in rows["body_actor"]:
        actors[e["name"]].append((e["start"],e["end"]))
    def duration(*names):
        return sum(run["wall_terms"].get(n,0) for n in names)*MS
    phases = dict(attention=duration("body"), output=duration("packet_head","head_vector_prep"),
                  experts=duration("carried_pi_and_consumer","expert_work","expert_gate",
                                   "sync_pi","host_gap","demand_head","demand_publish"))
    phases["other"] = wall*MS-sum(phases.values())
    lanes = dict(pi_reserved=occupied, pi_wire=wire, pi_held=held, pi_setup=setup,
                 pi_service_unknown=unresolved, pi_unlocated=unlocated, pi_unreserved=unreserved,
                 pi_idle_known=idle+setup+held, pi_outside=idle, pi_held_during_expert=intersect(held,exp),
                 pi_held_body=intersect(held,body), pi_held_expert=spans_held(demand),
                 pi_outside_expert=intersect(idle,exp),pi_outside_body=intersect(idle,body),
                 pi_outside_head=intersect(idle,head), expert_compute=exp,
                 sd_demand=spans(rows["sd_service"]),sd_early=spans(rows["sd_job_envelope"]),
                 sd_envelopes=sd,sd_outside=gaps(sd,0,wall),
                 pi_wire_in_sd_envelope=intersect(wire,sd),
                 head_consumer=spans(rows["head_consumer"]))
    for k,v in actors.items():
        lanes["pi_outside_"+k]=intersect(idle,union(v))
        lanes["actor_"+k]=v
    for k,v in states.items():
        lanes["next_"+k]=v
    return dict(token_ms=wall*MS, phases_ms=phases, lanes={k:stats(v) for k,v in lanes.items()},
                terms_ms={k:v*MS for k,v in run["wall_terms"].items()},
                modeled_service=service_rates(resolved),
                next_counts={k:len(v) for k,v in states.items()},
                pi_transfers=len(pi), pi_bytes=sum(p.get("wire_bytes",p["bytes"]) for p in pi),
                sd_jobs=len(rows["sd_service"])+len(rows["sd_job_envelope"]))


def spans_held(group):
    return [(p["wire_end"],p["end"]) for p in group if p["wire_end"]<p["end"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    args = parser.parse_args()
    print(json.dumps({name:inspect(run) for name,run in json.loads(args.traces.read_bytes()).items()},indent=2))
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.20.7
