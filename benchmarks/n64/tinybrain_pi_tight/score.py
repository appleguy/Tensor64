"""Reweight two isolated V6PT passes against the physical .386 TBTP timeline.

All intervals in Count ticks. A bracket is a host observation, never DAT or PI
wire utilization. A signed residual is conditional on the solo service proxy.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

if __package__:
    from .check_receipt import geometry, validate
else:
    from check_receipt import geometry, validate

HZ = 46_875_000


def overlap(start, end, windows):
    # Union, even if multiple readers hold overlapping leases.
    result = 0
    for lo, hi in windows:
        if lo >= end:
            break
        if hi > start:
            result += min(hi, end) - max(lo, start)
            start = max(start, hi)
            if start >= end:
                break
    return result


def observed(d):
    decision = d["decision"]
    if (d["schema"] != "tick-native-decode-resource-timeline-v1" or d["hz"] != HZ
            or [decision[k] for k in ("step", "live", "input", "output")] != [1, 24, 31928, 21661]
            or not d["raw_log_replayed"] or d["capture_status"] != "complete"
            or not d["idle_recovery"]):
        raise ValueError("expected recovered .386 physical decision")
    jobs = [r for r in d["requests"] if r["rail"] == 0]
    keys = [(r["cart"], r["dram"], r["sectors"]*512) for r in jobs]
    if Counter(keys) != Counter({(a, b, n): f for a, b, n, f in geometry()}):
        raise ValueError("different PI source, destination, size or frequency")
    idx = {(a, b, n): i for i, (a, b, n, _) in enumerate(geometry())}
    cpu = sorted((r["use"]["lo"], r["use"]["hi"]) for r in jobs)
    sd = sorted((r["ticks"]["sd_lo"], r["ticks"]["sd_result"]) for r in jobs)
    events = []
    for job, key in zip(jobs, keys):
        t = job["ticks"]
        lo, post, idle, end = (t[k] for k in ("pi_lo", "pi_hi", "pi_idle", "pi_join"))
        if not decision["lo"] <= lo <= post <= idle <= end <= decision["hi"]:
            raise ValueError("broken PI bracket")
        phase, = (p for p in d["core_phases"] if p["lo"] <= lo < p["hi"])
        cpu_ticks = overlap(lo, idle, cpu)
        sd_ticks = overlap(lo, idle, sd)
        events.append(dict(id=job["id"], index=idx[key], phase=phase["kind"], size=key[2],
                           issue=post-lo, first_idle=idle-lo, handback=end-idle,
                           joined=end-lo, cpu=cpu_ticks, sd=sd_ticks,
                           pending=("cpu" if cpu_ticks else "")+("sd" if sd_ticks else "") or "solo"))
    return events


def prefill_control(ref, events):
    """Same cart offset, length and displacement in the other linked lease."""
    if (ref["schema"] != "tick-native-resource-timeline-v1" or ref["hz"] != HZ
            or not ref["raw_log_replayed"] or not ref["idle_recovery"]):
        raise ValueError("expected replayed .382 control")
    delta = 0x2ce280 - 0x2bb800
    serial = ref["prefill_layer"]["serial"]["requests"]
    paired = ref["prefill_layer"]["overlap"]["requests"]

    def key(r):
        return r["cart"], r["dram"]+delta, r["sectors"]*512

    if Counter(map(key, serial)) != Counter(map(key, paired)):
        raise ValueError("prefill arms have different geometries")

    def summary(values):
        return dict(n=len(values), minimum=min(values), median=median(values),
                    maximum=max(values), total=sum(values))

    def stats(requests, shape):
        ticks = [r["offset_counts"] for r in requests if key(r) == shape]
        return summary([t["pi_idle"]-t["pi_lo"] for t in ticks])

    rows = []
    for i, (a, b, n, freq) in enumerate(geometry()):
        shape = a, b, n
        if not any(key(r) == shape for r in serial):
            continue
        live = [e for e in events if e["index"] == i]
        bins = {p: summary([e["first_idle"] for e in live if e["pending"] == p])
                for p in sorted({e["pending"] for e in live})}
        rows.append(dict(index=i, size=n, frequency=freq, serial=stats(serial, shape),
                         overlap=stats(paired, shape), live=bins))
    actual = sum(b["total"] for r in rows for b in r["live"].values())
    metrics = dict(matched_shapes=len(rows), matched_requests=sum(r["frequency"] for r in rows),
                   matched_bytes=sum(r["size"]*r["frequency"] for r in rows),
                   matched_live_s=actual/HZ)
    for k in ("minimum", "median", "maximum"):
        proxy = sum(r["frequency"]*r["serial"][k] for r in rows)
        metrics["serial_"+k+"_s"] = proxy/HZ
        metrics["live_minus_serial_"+k+"_s"] = (actual-proxy)/HZ
    for kind in sorted({k for r in rows for k in r["live"]}):
        pairs = [(r["live"][kind], r["serial"]["median"]) for r in rows if kind in r["live"]]
        metrics[kind+"_matched_n"] = sum(b["n"] for b, _ in pairs)
        metrics[kind+"_signed_excess_s"] = sum(b["total"]-b["n"]*m for b, m in pairs)/HZ
    return dict(displacement=delta, rows=rows, metrics=metrics)


def compare(d, tight=None, prefill=None):
    events = observed(d)
    variants = []
    for i, (src, dst, size, freq) in enumerate(geometry()):
        latencies = sorted(e["first_idle"] for e in events if e["index"] == i)
        v = dict(index=i, src=hex(src), dst=hex(dst), size=size, frequency=freq,
                 observed_min=latencies[0], observed_max=latencies[-1],
                 observed_total=sum(latencies))
        if tight is not None:
            pair = [tight["cases"][i], tight["cases"][31-i]]
            if not tight["physical"] or any(
                    (r["index"], r["src"], r["dst"], r["bytes"]) != (i, src, dst, size)
                    for r in pair):
                raise ValueError("tight receipts must be matched physical cases")
            v.update(forward=pair[0], reverse=pair[1],
                     lower=min(r["lower"] for r in pair), upper=max(r["upper"] for r in pair))
        variants.append(v)
    for e in events:
        v = variants[e["index"]]
        e["above_min"] = e["first_idle"]-v["observed_min"]
        if tight is not None:
            e.update(lower=v["lower"], upper=v["upper"], forward=v["forward"]["upper"],
                     reverse=v["reverse"]["upper"], residual_low=e["first_idle"]-v["upper"],
                     residual_high=e["first_idle"]-v["lower"])

    def stats(group):
        fields = ["size", "issue", "first_idle", "handback", "joined", "cpu", "sd", "above_min"]
        if tight is not None:
            fields += ["lower", "upper", "forward", "reverse", "residual_low", "residual_high"]
        sums = {k: sum(e[k] for e in group) for k in fields}
        sums["count"] = len(group)
        if tight is not None:
            sums.update(below=sum(e["residual_high"] < 0 for e in group),
                        above=sum(e["residual_low"] > 0 for e in group))
        return sums

    def groups(key):
        return {k: stats([e for e in events if e[key] == k])
                for k in sorted(set(e[key] for e in events))}

    totals = stats(events)
    metrics = dict(decision_wall_s=(d["decision"]["hi"]-d["decision"]["lo"])/HZ,
                   staged_bytes=totals["size"], staged_count=totals["count"],
                   shape_count=len(variants), **{k+"_s": totals[k]/HZ for k in
                   ("issue", "first_idle", "handback", "joined", "cpu", "sd", "above_min")})
    if tight is not None:
        metrics.update({"proxy_"+k+"_s": totals[k]/HZ for k in
                        ("lower", "upper", "forward", "reverse", "residual_low", "residual_high")})
        metrics.update(tight_cases=len(tight["cases"]), below_proxy=totals["below"],
                       above_proxy=totals["above"], max_idle_gap=max(r["idle_gap"] for r in tight["cases"]),
                       proxy_min_MBps=totals["size"]*HZ/totals["upper"]/1e6,
                       proxy_max_MBps=totals["size"]*HZ/totals["lower"]/1e6)
    control = prefill_control(prefill, events) if prefill is not None else None
    if control is not None:
        metrics.update(control["metrics"])
    return dict(hz=HZ, metrics=metrics, totals=totals, by_phase=groups("phase"), prefill=control,
                by_pending=groups("pending"), by_index=groups("index"), shapes=variants,
                events=events, limitations="Solo control, two observations per shape. "
                "Conditional residual includes polling cadence, code and contention changes. "
                "CPU use and outstanding SD can overlap. No direct bus or token gain estimate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--tight", type=Path, help="V6PT physical USB log")
    parser.add_argument("--prefill", type=Path, help="Optional .382 timeline with relocated RDRAM")
    args = parser.parse_args()
    receipt = validate(args.tight.read_text()) if args.tight else None
    ref = json.loads(args.prefill.read_text()) if args.prefill else None
    print(json.dumps(compare(json.loads(args.timeline.read_text()), receipt, ref), indent=2))
