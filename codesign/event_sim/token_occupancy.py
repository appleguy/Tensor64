"""Measure buffer, transfer, and execution intervals on an annotated token.

An engine reservation lasts until the host joins. Only a subset of the
trace records estimated wire completion. Never substitute end-of-lease for
an unobserved wire endpoint, nor sum concurrent spans into elapsed time.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .image_c_sd import EXPERT_BANDS


def union(spans):
    result = []
    for a, b in sorted(spans):
        if b < a:
            raise ValueError("inverted interval")
        if a == b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def disjoint(spans):
    intervals = list(spans)
    result = union(intervals)
    if length(result) != length(intervals):
        raise ValueError("overlapping exclusive reservations")
    return result


def length(spans):
    return sum(b - a for a, b in spans)


def intersect(a, b):
    """Intersect ordered unions of half-open intervals."""
    i = j = 0
    pieces = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            pieces.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return pieces


def gaps(spans, start, end):
    out = []
    for a, b in intersect([(start, end)], spans):
        if start < a:
            out.append((start, a))
        start = b
    if start < end:
        out.append((start, end))
    return out


def spans(events):
    return [(x["start"], x["end"]) for x in events]


def peak(leases):
    # Returns before issues for touching leases. An empty lease never counts.
    edges = sorted((t, signed) for a, b, size in leases if a < b
                   for t, signed in ((a, size), (b, -size)))
    current = high = 0
    for _, change in edges:
        current += change
        high = max(high, current)
    return high


def owners(events):
    """Validate the byte range, lifetime and source of every expert PI."""
    writers, live = defaultdict(list), defaultdict(list)
    leases = []
    for e in events:
        if e["kind"] in ("pin_lease", "temp_lease"):
            a, b, addr, size = e["start"], e["end"], e["cart"], e["bytes"]
            if size != 131072 or addr % size or a >= b:
                raise ValueError("misaligned warm page")
            live[addr].append((a, b))
            leases.append((a, b, size))
        if e["kind"] in ("pin_lease", "sd_service", "sd_job_envelope"):
            size = e["bytes"] if "bytes" in e else e["sectors"] * 512
            writers[e["layer"], e["key"]].append((e, size))
    for intervals in live.values():
        disjoint(intervals)
    sources = Counter()
    holes = 0
    by_dest = defaultdict(list)
    ack = defaultdict(int)
    fragments = defaultdict(dict)
    for p in sorted((e for e in events if e["kind"] == "pi" and "rank" in e),
                    key=lambda e: e["end"]):
        by_dest[p["layer"], p["band"]].append(p)
        if (p["cart"] // 131072 != (p["cart"] + p["bytes"]-1) // 131072
                or p["bytes"] <= 0 or p["bytes"] % 512):
            raise ValueError("invalid cart page cut")
        if p["head"] < p["head_required"]:
            raise ValueError("unobserved source fence")
        cursor = 0
        for w, n in sorted(writers[p["layer"], p["key"]], key=lambda x:x[0]["file_sector"]):
            delta = (p["file_sector"] - w["file_sector"]) * 512
            offset = cursor + delta
            if not 0 <= offset < n:
                continue
            if p["cart"] + cursor != w["cart"] + offset:
                raise ValueError("misdirected PI source")
            if w["kind"] == "pin_lease":
                if w["start"] > p["start"] or w["end"] < p["end"]:
                    raise ValueError("applying unpinned data")
            else:
                if w["job"] >= p["head"] or w["visible_by"] > p["start"]:
                    raise ValueError("unpublished source")
                if w["kind"] == "sd_job_envelope" and not any(
                        lo <= w["start"] and hi >= p["end"] for lo, hi in live[w["cart"]]):
                    raise ValueError("temporary page released before PI join")
            amount = min(n - offset, p["bytes"] - cursor)
            sources[w["kind"]] += amount
            cursor += amount
            if cursor == p["bytes"]:
                break
        if cursor != p["bytes"]:
            raise ValueError("incomplete PI source")
        # ACK is the contiguous prefix at this join, even if the later
        # fragment was transferred first. Validate it independently of HEAD.
        key = p["layer"], p["rank"]
        start = p["weight_sector"]
        if start < ack[key] or start in fragments[key]:
            raise ValueError("duplicate source interval")
        fragments[key][start] = start + p["bytes"] // 512
        while ack[key] in fragments[key]:
            ack[key] = fragments[key].pop(ack[key])
        if p["ack_sectors"] != ack[key]:
            raise ValueError("ACK crossed a gap or omitted joined data")
        if p["overlap"] == "high":
            holes += 1
    if any(fragments.values()):
        raise ValueError("unfinished prefix")
    # A new scratch write may overlap host computation, but must never
    # overwrite bytes whose PI join is still pending. Check from TAIL.
    release = {}
    by_layer = defaultdict(list)
    for e in events:
        if e["kind"] == "demand_publish":
            cursor = e["tail"] - sum(n for _,n in e["ring_cuts"])
            for start,n in e["ring_cuts"]:
                if start != cursor % 64 or not 0 < n <= 64-start:
                    raise ValueError("invalid publication across ring wrap")
                for job in range(cursor, cursor+n):
                    if job in release:
                        raise ValueError("duplicate ring publication")
                    release[job] = e["end"]
                cursor += n
        elif e["kind"] == "pi" and "rank" in e:
            by_layer[e["layer"]].append(e)
    checked = Counter()
    for w in events:
        if w["kind"] == "sd_service":
            layer = w["layer"]
            if w["job"] not in release:
                raise ValueError("unpublished SD job")
            publish = release.pop(w["job"])
            checked[layer] += 1
            if publish > w["start"]:
                raise ValueError("service before TAIL")
            for addr, intervals in live.items():
                if addr < w["cart"]+512*w["sectors"] and w["cart"] < addr+131072:
                    if any(a < w["end"] and b > publish for a,b in intervals):
                        raise ValueError("scratch write overlaps a live page")
            for p in by_layer[layer]:
                if (p["rank"] < w["rank"] and p["end"] > publish and
                    p["cart"] < w["cart"]+512*w["sectors"] and w["cart"] < p["cart"]+p["bytes"]):
                    raise ValueError("scratch destination still live at TAIL")
    if release:
        raise ValueError("published job missing service")
    slot_spans = defaultdict(list)
    for c in events:
        if c["kind"] != "expert_consumer":
            continue
        parts = by_dest.pop((c["layer"], c["band"]), ())
        if not parts or any((p["rank"], p["key"]) != (c["rank"], c["key"]) for p in parts):
            raise ValueError("incorrect consumer source")
        if max(p["end"] for p in parts) > c["start"] or any(p["slot"] != c["slot"] for p in parts):
            raise ValueError("expert issued before PI join or in the wrong slot")
        dst = disjoint((p["rdram_slot_offset"], p["rdram_slot_offset"]+p["bytes"]) for p in parts)
        if dst != [(0, EXPERT_BANDS[c["local_band"]])]:
            raise ValueError("destination hole")
        slot_spans[c["slot"]].append((min(p["start"] for p in parts), c["end"]))
    if by_dest:
        raise ValueError("unconsumed PI")
    count = peak([(a, b, 1) for slots in slot_spans.values() for a, b in disjoint(slots)])
    return dict(sources=dict(sources), high_first=holes, destination_peak=count,
                warm_and_temporary_peak_bytes=peak(leases), checked_scratch_jobs=sum(checked.values()))


def measure(run):
    kinds = defaultdict(list)
    for e in run["events"]:
        kinds[e["kind"]].append(e)
    wall = run["wall"]
    if disjoint(spans(e for e in run["events"] if e.get("additive"))) != [(0, wall)]:
        raise ValueError("additive spans must partition the wall")
    jobs = kinds["sd_service"] + kinds["sd_job_envelope"]
    sd = disjoint(spans(jobs))
    pi = disjoint(spans(kinds["pi"]))
    explicit = [p for p in kinds["pi"] if "wire_end" in p]
    wire = disjoint((p["wire_start"], p["wire_end"]) for p in explicit)
    postwire = disjoint((p["wire_end"], p["end"]) for p in explicit)
    if any(not p["start"] <= p["wire_start"] <= p["wire_end"] <= p["end"]
           for p in explicit):
        raise ValueError("PI service outside reservation")
    free = gaps(pi, 0, wall)
    work = disjoint(spans(kinds["expert_consumer"] + kinds["head_consumer"]))
    demand = disjoint((layer["demand_start"], layer["demand_start"]+layer["demand_count"])
                      for layer in run["layers"])
    free_demand = intersect(demand, free)
    idle = disjoint(spans(kinds["demand_idle"]))
    labels = {}
    for name, spanset in kinds.items():
        terms = union(spans(e for e in spanset if e.get("additive")))
        if amount := length(intersect(free_demand, terms)):
            labels[name] = amount
    if sum(labels.values()) != length(free_demand):
        raise ValueError("unattributed gap inside demand")
    owners_checked = owners(run["events"])
    unused = [e for e in kinds["sd_job_envelope"] if not e["useful"]]
    uncovered = gaps(sd, 0, wall)
    pauses = sorted(((b-a, a, b) for a,b in free_demand), reverse=True)
    return dict(wall=wall, sd_envelopes=length(sd), sd_jobs=len(jobs),
                sd_bytes=sum(e["sectors"]*512 for e in jobs),
                unused_early_bytes=sum(e["sectors"]*512 for e in unused),
                pi_bytes=sum(e["bytes"] for e in kinds["pi"]), pi_reserved=length(pi),
                pi_free=length(free), pi_with_wire=len(explicit), pi_service_known=length(wire),
                pi_after_service=length(postwire),
                pi_after_service_with_consumer=length(intersect(postwire,work)),
                sd_and_pi=length(intersect(sd,pi)), sd_and_wire=length(intersect(sd,wire)),
                idle_inside_sd=length(intersect(idle,sd)), sd_free=length(uncovered),
                sd_free_inside_demand=length(intersect(uncovered,demand)),
                demand=length(demand), free_demand=length(free_demand), free_terms=labels,
                longest_free=[dict(ticks=n,start=a,end=b) for n,a,b in pauses[:10]],
                ownership=owners_checked)


def analyze(data):
    runs = {key:measure(run) for key,run in data["runs"].items()}
    divisor = data["clock_hz"]/1000
    metrics = {}
    for key,r in runs.items():
        for name, value in r.items():
            if isinstance(value, (float,int)):
                suffix = "" if name.endswith(("_bytes","_jobs")) or name == "pi_with_wire" else "_ms"
                metrics[f"{key}_{name}{suffix}"] = value / divisor if suffix else value
        for name, value in r["free_terms"].items():
            metrics[f"{key}_pi_free_{name}_ms"] = value/divisor
        for name, value in r["ownership"].items():
            if name != "sources":
                metrics[f"{key}_{name}"] = value
        for name, value in r["ownership"]["sources"].items():
            metrics[f"{key}_pi_source_{name}_bytes"] = value
    return dict(runs=runs,metrics=metrics,clock=data["clock_hz"],
                caveat="SD envelopes include early gaps. PI service estimates exclude head and "
                       "embedding. Reserved-after-service time cannot be reused before join.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("metrics", type=Path)
    args = p.parse_args()
    result = analyze(json.loads(args.trace.read_bytes()))
    args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
