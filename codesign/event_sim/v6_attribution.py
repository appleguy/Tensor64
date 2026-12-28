"""Partition V6 trace time without turning empty lanes into free hardware.

Lane totals are parallel views of the same wall. Only the foreground column
is additive across causes. A reservation is never a claim of useful cycles.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
import re

from . import v6_sync_gates


LANES = ("foreground", "pi", "sd", "rsp", "sp_dma", "rdram")
HOST = ("cpu", "consumer", "host_fixed", "prep", "expert")
POST = re.compile(r"L(\d+) Publish (\d+) SD jobs$")
JOB = re.compile(r"L(\d+) HEAD (\d+) · expert \d+ · (\d+) sectors$")


def _publication(trace):
    """Recover the FIFO tail from old exports. Never map a partial list."""
    posts, jobs = defaultdict(list), defaultdict(list)
    for a, b, lanes, label in trace["spans"]:
        if "cpu" in lanes and (m := POST.fullmatch(label)):
            posts[m[1]].append((b, int(m[2])))
        if "sd" in lanes and (m := JOB.fullmatch(label)):
            jobs[m[1]].append((a, b, int(m[2]), int(m[3])))
    known = {}
    for layer, spans in jobs.items():
        spans.sort()
        pending = sum(n for _, n in posts[layer])
        if pending != len(spans):
            continue
        ready = (t for t, n in sorted(posts[layer]) for _ in range(n))
        for i, ((a, b, head, sectors), posted) in enumerate(zip(spans, ready, strict=True)):
            if posted > a or i and spans[i-1][2]+1 != head:
                raise ValueError("noncausal SD publication or skipped HEAD")
            known[a] = (posted, head, sectors, int(layer))
    return known


def _phases(trace):
    cuts = {0: ("setup", None)}
    end = 0
    for row in trace.get("layers", ()):
        start, exp, tail, stop = (row[k] for k in ("start", "expert", "expert_end", "end"))
        if not end <= start <= exp <= tail <= stop <= trace["ticks"]:
            raise ValueError("invalid layer boundaries")
        for pos, name in ((start, "reader"), (exp, "experts"), (tail, "combine")):
            cuts[pos] = (name, row["layer"])
        end = stop
        cuts[stop] = ("outside", None)
    if "readout_start" in trace:
        if not end <= trace["readout_start"] <= trace["ticks"]:
            raise ValueError("readout precedes last consumer")
        cuts[trace["readout_start"]] = ("readout", None)
    elif "head_count" in trace and not end:
        cuts[0] = ("readout", None)
    return cuts


def _sweep(trace):
    changes = defaultdict(list)
    phases = _phases(trace)
    for t in (0, *phases, trace["ticks"]):
        changes[t]
    def add(a, b, lane, key):
        if not 0 <= a < b <= trace["ticks"]:
            raise ValueError(f"invalid {lane} interval")
        changes[a].append((1, lane, key))
        changes[b].append((0, lane, key))
    for i, (a,b,units,_) in enumerate(trace["spans"]):
        for unit in units:
            if unit not in (*HOST,"sd","sd_window","pi","pi_owner","rsp","sp_dma"):
                raise ValueError(f"unmapped trace lane {unit}")
            add(a, b, unit, i)
    for i, w in enumerate(trace.get("waits", ())):
        if not w["end"] <= w["release"] <= trace["ticks"] or w["resource"] not in HOST:
            raise ValueError("invalid foreground release")
        add(w["start"], w["end"], "wait:"+w["resource"], i)
    active, last, phase = {}, 0, phases[0]
    for t, events in sorted(changes.items()):
        if last < t:
            yield last, t, phase, active
        for start, lane, i in sorted(events):
            if start:
                if lane in active:
                    raise ValueError(f"overlapping {lane} reservations")
                active[lane] = i
            elif active.pop(lane, None) != i:
                raise ValueError(f"lost {lane} reservation")
        last, phase = t, phases.get(t, phase)


def _foreground(trace, active, waits):
    hosts = [x for x in HOST if x in active]
    if not hosts and waits:
        if len(waits)>1:
            return "wait_multiple", "concurrent waits without a unique critical dependency"
        w = waits[0]
        return "wait_"+w["blocked_by"], w["cause"]
    if len(hosts)>1:
        return "combined", "multiple host reservations"
    if not hosts:
        if "pi" in active and trace["spans"][active["pi"]][3]=="Read first output band":
            return "wait_pi", "Opening output transfer"
        return "unknown", "no foreground observation"
    h = hosts[0]
    label = trace["spans"][active[h]][3]
    if h=="host_fixed":
        return "host_unresolved", "host cost without internal attribution"
    if h in ("consumer","expert"):
        return "combined", "CPU, RSP and SP DMA envelope"
    if h=="prep":
        return "preparation", "activation or image setup"
    if "Observed HEAD " in label or "early HEAD" in label:
        return "poll", "HEAD observation"
    if "Publish " in label or "list publication" in label:
        return "publish", "submit SD work"
    return "cpu", "host reservation"


def _pi(active, trace):
    if "pi" in active:
        label = trace["spans"][active["pi"]][3]
        if "cpu" in active and active["cpu"] == active["pi"]:
            return "host_and_pi"
        if "synchronous service" in label:
            return "synchronous_envelope"
        if "successor transfer estimate" in label:
            return "readout_estimate"
        return "transfer_interval"
    return "owner_only" if "pi_owner" in active else "unreserved"


def _sd(active, phase, layer, t, starts, known):
    if "sd" in active:
        return "demand_service"
    if "sd_window" in active:
        return "early_including_gaps"
    if phase=="experts":
        i = bisect_right(starts, t)
        if i<len(starts) and starts[i] in known and known[starts[i]][3]==layer:
            posted = known[starts[i]][0]
            return "await_publication" if t<posted else "posted_await_service"
    return "unreserved"


def _table():
    return {k:Counter() for k in (*LANES,"wait_cause","concurrent_wait","sd_wait_path","overlap",
                                   "pi_unreserved_during","sd_unreserved_during")}


def _sd_reason(active, trace, known, wait):
    if "sd_window" in active:
        return "early prefix including gaps"
    if "sd" not in active:
        return "no simultaneous SD interval"
    current = known.get(trace["spans"][active["sd"]][0])
    if current is None or "required_head" not in wait:
        return "transfer identity unresolved"
    if current[1] == wait["required_head"]:
        return "required job in service"
    if current[1] < wait["required_head"]:
        return "earlier FIFO job in service"
    return "HEAD order unresolved"


def _signal(resource, active):
    if resource in active:
        return "reserved"
    if any(x in active for x in ("consumer","expert","prep")):
        return "bundled"
    if resource=="sp_dma" and "rsp" in active:
        return "inside_rsp_reservation"
    return "unobserved"


def _summary(table, scale):
    return {k:{name:round(n/scale,6) for name,n in counts.most_common()}
            for k,counts in table.items()}


def account(trace, *, intervals=None):
    """Return an additive partition per resource and evidence for cross-lane waits."""
    hz, ticks = trace["hz"], trace["ticks"]
    if not (isfinite(hz) and isfinite(ticks) and hz>0 and ticks>0):
        raise ValueError("invalid trace clock")
    scale = hz/1000
    known = _publication(trace)
    sync = v6_sync_gates.classify(trace)
    sync_sd = Counter()
    starts = sorted(a for a,b,units,_ in trace["spans"] if "sd" in units)
    total = _table()
    phases, layers = defaultdict(_table), defaultdict(_table)
    costs, biggest = Counter(), {}
    for a,b,(phase,layer),active in _sweep(trace):
        waits = [trace["waits"][i] for k,i in active.items() if k.startswith("wait:")]
        if any(w["resource"] in active for w in waits):
            raise ValueError("foreground resource working during its own wait")
        fg, cause = _foreground(trace,active,waits)
        pi, sd = _pi(active,trace), _sd(active,phase,layer,a,starts,known)
        states = dict(foreground=fg, pi=pi, sd=sd,
                      rsp=_signal("rsp",active), sp_dma=_signal("sp_dma",active),
                      rdram="unobserved")
        cost = b-a
        piece = sync.get(active.get("wait:consumer"))
        if piece:
            sync_sd[sd] += cost
        blocked = fg.startswith("wait_")
        p, s = pi!="unreserved", sd in ("demand_service","early_including_gaps")
        for table in (total, phases[phase], *([layers[layer]] if layer is not None else [])):
            for lane, state in states.items():
                table[lane][state] += cost
            if blocked:
                table["wait_cause"][cause] += cost
            if not blocked or len(waits)>1:
                for w in waits:
                    table["concurrent_wait"][w["resource"]+" · "+w["cause"]] += cost
            if fg=="wait_sd":
                table["sd_wait_path"][_sd_reason(active, trace, known, waits[0])] += cost
            if not p:
                table["pi_unreserved_during"][cause if blocked else fg] += cost
            if not s:
                table["sd_unreserved_during"][cause if blocked else fg] += cost
            if p and s:
                table["overlap"]["pi_and_sd_reserved"] += cost
            if p and fg=="combined":
                table["overlap"]["pi_with_combined_consumer"] += cost
            if s and fg=="combined":
                table["overlap"]["sd_with_combined_consumer"] += cost
        if blocked:
            costs[(phase,layer,cause)] += cost
            if len(waits)==1:
                w = waits[0]
                if cause not in biggest or w["end"]-w["start"] > biggest[cause]["ticks"]:
                    biggest[cause] = dict(w,ticks=w["end"]-w["start"],layer=layer,phase=phase)
        if intervals:
            # References index the input arrays, preserving the original
            # task, confidence and release without inferring a dependency.
            intervals(dict(start=a,end=b,phase=phase,layer=layer,states=states,
                           reason=cause,source_indices=dict(active),
                           **({"sync_piece":piece} if piece else {})))
    for lane in LANES:
        if abs(sum(total[lane].values())-ticks)>1e-6:
            raise ValueError(f"incomplete {lane} accounting")
    out = _summary(total, scale)
    gates = v6_sync_gates.summarize(sync,trace.get("waits",()),sync_sd,scale)
    return dict(schema="v6-resources-v1", unit="ms", wall_ms=ticks/scale,
                synchronous_pi=gates,
                totals=out, phases={k:_summary(v,scale) for k,v in phases.items()},
                layers={str(k):_summary(v,scale) for k,v in layers.items()},
                demand=dict(jobs=len(starts), linked_posts=len(known),
                            linked_bytes=sum(job[2]*512 for job in known.values())),
                hotspots=[dict(phase=k[0],layer=k[1],cause=k[2],ms=n/scale)
                          for k,n in costs.most_common(10)],
                largest_observed_wait_ticks=biggest,
                limits=["Only foreground sums to wall across causes. Other lanes run in parallel.",
                        "Unreserved time does not prove usable idle time. Bundled spans hide internal clocks.",
                        "Concurrent waits are nonadditive. RDRAM arbitration has no independent clock here.",
                        "Gap context is concurrent activity, not a proven blocker. SD early windows include gaps.",
                        "Snapshot of a conditional schedule. Wait savings require rescheduling."])

def readout_probe(trace, fraction=0.1):
    """Move each readout join after both producers on a fixed, one-band lead.

    Only scheduled successor windows can shrink. Keep all pick, launch, cold
    read, residual and observation fees. The published PI intervals are estimates
    censored by consumer time. Results are conditional on those exact estimates.
    """
    if not 0 < fraction < 1:
        raise ValueError("invalid work reduction")
    start = trace.get("readout_start")
    if start is None or not trace.get("readout", {}).get("signed"):
        return None
    bands = {}
    for a,b,units,label in trace["spans"]:
        if a < start:
            continue
        if "sd" in units or "sd_window" in units:
            return None
        m = re.match(r"Output (\d+) · \d+ rows (.+)",label)
        if not m:
            continue
        row = bands.setdefault(int(m[1]), {})
        suffix = m[2]
        if "consumer" in units:
            row["work"] = (a,b)
        elif suffix=="successor transfer estimate":
            row["pi"] = (a,b)
        elif suffix=="update best":
            row["pick"] = (a,b)
    n = trace["readout"]["requests"]
    if n < 2 or set(bands) != set(range(n)):
        return None
    jobs = []
    for i in range(n):
        band = bands[i]
        if not {"work","pick"} <= band.keys() or ("pi" in band) != (i<n-1):
            return None
        a,b = band["work"]
        p,q = band["pick"]
        u,v = band.get("pi",(a,a))
        if p!=b or a!=u or v>q:
            raise ValueError("incompatible signed readout dependencies")
        jobs.append((b-a,q-p,v-u))
    per_ms = trace["hz"]/1000
    answer = {}
    for name, consumer, pi in (("consumer",True,False),("pi",False,True),("both",True,True)):
        freed_work = freed_pi = exposed = 0
        for work, pick, wire in jobs:
            dw = round(work*fraction) if consumer else 0
            dp = round(wire*fraction) if pi else 0
            freed_work += dw
            freed_pi += dp
            exposed += max(0, wire-dp-(work-dw+pick))
        answer[name] = dict(freed_consumer_ms=freed_work/per_ms, freed_pi_ms=freed_pi/per_ms,
                            additional_join_wait_ms=exposed/per_ms,
                            wall_saved_ms=(freed_work-exposed)/per_ms)
    answer["interaction_ms"] = (answer["both"]["wall_saved_ms"] -
                                answer["consumer"]["wall_saved_ms"] - answer["pi"]["wall_saved_ms"])
    return dict(basis="conditional fixed-order output only, successor PI estimates held as baseline",
                fraction=fraction, bands=n, results=answer)


def annotate(trace):
    """Recompute after a schedule change. Never inherit a stale attribution."""
    result = account(trace)
    probe = readout_probe(trace)
    if probe is not None:
        result["readout_probe"] = probe
    trace["attribution"] = result
    return trace


def compare(before, after):
    """Positive changes mean less time in that state. Retain ties and new waits."""
    identity = ("id","step","live","hz")
    def route(trace):
        return [(x["layer"], x.get("keys")) for x in trace.get("layers", ())]
    if (any(k not in before or before[k]!=after.get(k) for k in identity) or
            not route(before) or any(not keys for _, keys in route(before)) or
            route(before)!=route(after) or
            before.get("readout",{}).get("pi_bytes") != after.get("readout",{}).get("pi_bytes")):
        raise ValueError("comparison requires matching prediction, logical routes and output payload")
    a,b = (annotate(x)["attribution"] for x in (before,after))
    delta = {}
    for k in a["totals"]:
        x,y = (r["totals"][k] for r in (a,b))
        delta[k] = {s:round(x.get(s,0)-y.get(s,0),6) for s in sorted(x.keys()|y.keys())}
    return dict(wall_saved_ms=a["wall_ms"]-b["wall_ms"], ms_removed=delta,
                wait_increases_ms={k:-v for k,v in delta["wait_cause"].items() if v<0},
                basis="same logical routes, signed time differences, no credit for summed parallel work")


def suite(trace, data):
    """Apply only a fixed terminal kernel sensitivity, leaving prefill unchanged."""
    probe = readout_probe(trace)
    if not probe or trace["readout"]["workload"]!="strips":
        raise ValueError("requires the independent signed strips readout")
    head = data["heads"][str(32000)]["strips"]
    if trace["ticks"]-trace["readout_start"] != head["count"] or any(
            trace["readout"][k] != head["stats"][k] for k in ("requests","pi_bytes","tail")):
        raise ValueError("readout price does not match the suite")
    reader, donor = trace["reader"], trace["arm"].split("/")[1]
    if trace.get("policy") != data["policy"]:
        raise ValueError("policy mismatch")
    groups = data["results"][reader]["donors"][donor]["arms"]
    turns = groups["strips"]["turns"]
    if not turns or not any(t["id"] == trace.get("id") and
                            1 <= trace.get("step",0) <= t["steps"] and
                            t["prompt"]+trace["step"] == trace.get("live") for t in turns):
        raise ValueError("trace prediction absent from suite")
    if any(t["steps"] != t["generated"]-1 or t["steps"]<0 for t in turns):
        raise ValueError("wrong first prediction boundary")
    baseline = groups["fixed"]["turns"]
    def signature(rows):
        return [(r["id"],r["prompt"],r["generated"],r["reason"]) for r in rows]
    if signature(turns)!=signature(baseline):
        raise ValueError("different turn tape")
    steps = sum(t["steps"] for t in turns)
    seconds = sum(t["turn_ms"] for t in turns)/1000
    cases = len(turns)
    fixed = sum(t["turn_ms"] for t in baseline)/1000
    return dict(requests=cases, later=steps, fixed_s=fixed/cases, mean_s=seconds/cases,
                first_s=sum(t["prefill_ms"] for t in turns)/1000/cases,
                mean_later_ms=sum(t["decode_ms"] for t in turns)/steps if steps else None,
                probe_later_only={arm:dict(mean_saved_s=(saved:=row["wall_saved_ms"]*steps/1000/cases),
                                           mean_s=seconds/cases-saved)
                                  for arm,row in probe["results"].items() if isinstance(row,dict)},
                basis="same readout on every later prediction, no first-response credit")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--against", type=Path, help="matched baseline")
    p.add_argument("--suite", type=Path, help="signed-readout suite for a later-only sensitivity")
    p.add_argument("--intervals", type=Path, help="write disjoint JSON lines with source span and wait indices")
    args = p.parse_args()
    source = json.loads(args.trace.read_bytes())
    if args.intervals:
        with args.intervals.open("x") as f:
            result = account(source, intervals=lambda row: print(json.dumps(row, separators=(",",":")), file=f))
    else:
        result = account(source)
    probe = readout_probe(source)
    if probe is not None:
        result["readout_probe"] = probe
    result["source"] = str(args.trace)
    result["evidence"] = source.get("evidence","trace only")
    if args.against:
        result["baseline"] = str(args.against)
        result["comparison"] = compare(json.loads(args.against.read_bytes()), source)
    if args.suite:
        result["suite"] = suite(source, json.loads(args.suite.read_bytes()))
    metrics = dict(wall_ms=result["wall_ms"])
    sync = result["synchronous_pi"]
    for gate,group in sync["by_gate"].items():
        metrics["sync_"+gate+"_ms"] = group["ms"]
    metrics["sync_carried_inside_consumer_ms"] = sync["carried_inside_consumer_ms"]
    metrics["sync_candidate_first_envelope_ms"] = sum(
        r["envelope_ms"] for r in sync["first_fragment_candidates"])
    for lane in LANES:
        for name,value in result["totals"][lane].items():
            metrics[lane+"_"+name+"_ms"] = value
    if probe:
        for name in ("consumer","pi","both"):
            metrics["probe_"+name+"_saved_ms"] = probe["results"][name]["wall_saved_ms"]
        metrics["probe_interaction_ms"] = probe["results"]["interaction_ms"]
    if "comparison" in result:
        metrics["matched_wall_saved_ms"] = result["comparison"]["wall_saved_ms"]
    if "suite" in result:
        metrics["mean_s"] = result["suite"]["mean_s"]
        metrics["probe_both_mean_saved_s"] = result["suite"]["probe_later_only"]["both"]["mean_saved_s"]
    result["metrics"] = metrics
    print(json.dumps(result, allow_nan=False, separators=(",",":")))


if __name__=="__main__":
    main()
