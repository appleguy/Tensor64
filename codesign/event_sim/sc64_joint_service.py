"""Score the decoded ten-arm Image C joint-service measurement.

All intervals are on the case's own Count axis. The PI busy witness brackets
end-to-end service, not individual /RD events. The SD recorder sees DAT busy
and DMA busy, not SDRAM commits. Never add a late HEAD poll to card service.
"""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

HZ = 46_875_000
MHZ = HZ / 1e6
PAGE = 131_072
MIB = 1 << 20
NAMES = ("s", "p64", "j64", "p16", "j16", "j16", "p16", "j64", "p64", "s")
# joint, matching PI only, matching SD only. Pair forwards and backwards.
MATCHES = ((2, 1, 0), (7, 8, 9), (4, 3, 0), (5, 6, 9))


def rate(size, ticks):
    return size * MHZ / ticks if ticks > 0 else None


def bounds(size, span):
    return [rate(size, span[1]), rate(size, span[0])]


def summary(values):
    data = sorted(values)
    if not data:
        return None
    return dict(n=len(data), mean=mean(data), min=data[0], median=median(data),
                p05=data[ceil(.05 * len(data)) - 1], p95=data[ceil(.95 * len(data)) - 1],
                max=data[-1], total=sum(data))


def span(x, y):
    """Signed difference of two uncertain endpoints, x minus y."""
    return [x[0] - y[1], x[1] - y[0]]


def intersect(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def add(pairs):
    return [sum(p[k] for p in pairs) for k in (0, 1)]


def true_window(begin, end):
    return (begin[1], end[0])


def pulse(case, raw):
    """Return CP0 bounds for both recorder edges, conserving the marker uncertainty."""
    t = case["trace"]
    lo, hi = t["offset_ns"]
    tick = t["tick_ns"]
    return [[(x + lo - tick) * 3 / 64, (x + hi + tick) * 3 / 64] for x in raw]


def service_stats(rows):
    times = [p["service"] for p in rows]
    if not times:
        return None
    sums = add(times)
    size = sum(p["bytes"] for p in rows)
    return dict(bytes=size, count=sums, MBps=bounds(size, sums),
                midpoint_MBps=rate(size, mean(sums)),
                per_request_MBps=summary(rate(p["bytes"], mean(p["service"])) for p in rows),
                per_request_count=summary(mean(t) for t in times),
                uncertainty_count=summary(t[1] - t[0] for t in times))


def score_pi(case):
    pi = case["pi"]
    if not pi:
        return None
    gaps = [p["gap"] for p in pi[1:]]
    live = span(pi[-1]["finish"], pi[0]["start"])
    # The bracket covers all instructions of the fixed train including its gaps.
    host = pi[-1]["join_hi"] - pi[0]["launch_lo"]
    amount = sum(p["bytes"] for p in pi)
    return dict(bytes=amount, requests=len(pi), first_launch=pi[0]["launch_lo"],
                last_join=pi[-1]["join_hi"], host_count=host,
                host_MBps=rate(amount, host), train_count=live, train_MBps=bounds(amount, live),
                busy_seen=sum(bool(p["status"] & 1) for p in pi),
                service=service_stats(pi), gap_count=add(gaps),
                gap_mid=summary(map(mean, gaps)),
                reissue_count=summary(p["len_lo"] - prev["join_hi"]
                                      for prev, p in zip(pi, pi[1:])),
                end_to_join_count=add([[p["join_hi"] - p["finish"][1],
                                       p["join_hi"] - p["finish"][0]] for p in pi]),
                after_join_to_first_head=case["first_poll"] - pi[-1]["join_hi"],
                # Keep straddling requests separate from either pool.
                below_1MiB=service_stats([p for p in pi if p["dram"] + p["bytes"] <= MIB]),
                across_1MiB=service_stats([p for p in pi if p["dram"] < MIB < p["dram"]+p["bytes"]]),
                above_1MiB=service_stats([p for p in pi if p["dram"] >= MIB]),
                under_50_mid=[p["id"] for p in pi if rate(p["bytes"], mean(p["service"])) < 50],
                under_50_definite=[p["id"] for p in pi if (p["service"][0] > 0 and
                                   rate(p["bytes"], p["service"][0]) < 50)])


def sd_jobs(case, windows):
    if not case["jobs"]:
        return []
    t = case["trace"]
    margin = 2 * t["tick_ns"] * 3 / 64
    raw = zip(t["dat"]["pulses_ns"], t["dma"]["pulses_ns"], t["jobs"], strict=True)
    out = []
    for i, (dat, dma, j) in enumerate(raw):
        w, off = divmod(i, 8)
        left, right = min(dat[0], dma[0]), max(dat[1], dma[1])
        begin, end = pulse(case, [left, right])
        if j["job"] != i or list(j["endpoint_count"]) != end:
            raise ValueError("inconsistent SD edge")
        dt = (dat[1] - dat[0]) * 3 / 64
        out.append(dict(id=i, bytes=PAGE, lba=windows[w]["lba"] + off * 256,
                        cart=windows[w]["cart"] + off * PAGE, start=begin, finish=end,
                        dat=pulse(case, dat), dma=pulse(case, dma),
                        dat_count=dt, service=[dt - margin, dt + margin],
                        dma_count=(dma[1] - dma[0]) * 3 / 64,
                        engine_count=(right - left) * 3 / 64,
                        gap_count=None if i == 0 else j["gap_ns"] * 3 / 64))
    if len(out) != case["jobs"]:
        raise ValueError("incomplete SD job sequence")
    return out


def score_sd(case, jobs):
    if not jobs:
        return None
    amount = PAGE * len(jobs)
    duration = sum(j["engine_count"] for j in jobs)
    gaps = [j["gap_count"] for j in jobs[1:]]
    end = jobs[-1]["finish"]
    pi = case["pi"]
    return dict(bytes=amount, dat=service_stats(jobs),
                dma_count=sum(j["dma_count"] for j in jobs),
                engine_count=duration, engine_MBps=rate(amount, duration),
                gaps=summary(gaps), span_count=duration + sum(gaps),
                span_MBps=rate(amount, duration + sum(gaps)), endpoint=end,
                post_to_edge_MBps=bounds(amount, end),
                post_to_observed_MBps=rate(amount, case["guest_count"]),
                edge_to_observed=span([case["guest_count"], case["guest_count"]+1], end),
                drain_after_pi=span(end, pi[-1]["finish"]) if pi else None,
                clock_stops=len(case["trace"]["clock_stop"]["pulses_ns"]),
                jobs=jobs)


def match(joint, pi, sd, jobs, solo):
    """Keep the matching solo indices. Exclude partial work at either edge."""
    requests = joint["pi"]
    pi_span = true_window(requests[0]["start"], requests[-1]["finish"])
    sd_span = true_window(jobs[0]["start"], jobs[-1]["finish"])
    within = lambda row, win: win[0] <= row["start"][0] and row["finish"][1] <= win[1]
    by_id = [p["id"] for p in requests if within(p, sd_span)]
    by_job = [j["id"] for j in jobs if within(j, pi_span)]
    if not by_id or not by_job:
        raise ValueError("no complete requests in the common interior")
    both, single = [], []
    for k in by_id:
        a, b = requests[k], pi["pi"][k]
        if any(a[key] != b[key] for key in ("cart", "dram", "bytes", "id")):
            raise ValueError("PI controls differ")
        both.append(a)
        single.append(b)
    for k in by_job:
        if jobs[k]["lba"] != solo[k]["lba"] or jobs[k]["cart"] != solo[k]["cart"]:
            raise ValueError("SD controls differ")
    # Shared occupancy lower bound. A job can span multiple disjoint PI requests.
    def active(j, bus):
        return sum(intersect(true_window(p["start"], p["finish"]),
                             true_window(*j[bus])) for p in requests)

    def handoff(p):
        # Definitely moving across a complete gap from one busy envelope to the next.
        return any(p["start"][1] <= j["finish"][0] and p["finish"][0] >= nxt["start"][1]
                   for j, nxt in zip(jobs, jobs[1:]))

    crossing = [p["id"] for p in requests if handoff(p)]
    return dict(joint=joint["case"], pi_control=pi["case"], sd_control=sd["case"],
                common_count=intersect(pi_span, sd_span),
                pi_dat_min=sum(active(j, "dat") for j in jobs),
                pi_dma_min=sum(active(j, "dma") for j in jobs),
                pi_over_handoff=crossing, pi_ids=by_id, sd_ids=by_job,
                pi=contrast(single, both),
                sd=contrast([solo[k] for k in by_job], [jobs[k] for k in by_job]),
                after_1MiB=contrast([p for p in single if p["dram"] >= MIB],
                                    [p for p in both if p["dram"] >= MIB]))


def contrast(before, after):
    if not before:
        return None
    a, b = service_stats(before), service_stats(after)
    x, y = a["count"], b["count"]
    return dict(solo=a, joint=b, delta_count=span(y, x),
                delta_mid_count=mean(y) - mean(x),
                ratio_mid=mean(y)/mean(x),
                delta_by_id=summary(mean(j["service"]) - mean(i["service"])
                                    for i, j in zip(before, after, strict=True)))


def curve(rows, direction=0):
    """A service-only input for joint-price. Endpoints are conservative sensitivities."""
    out = []
    for bus, size, sample in (("pi", 16 << 10, rows[2:]), ("pi", 64 << 10, rows[:2]),
                              ("sd", PAGE, rows)):
        a, b = (add([r[bus][side]["count"] for r in sample]) for side in ("solo", "joint"))
        n = sum(len(r[bus + "_ids"]) for r in sample)
        # SD controls are reused once per PI size, equally weighted on both sides.
        out.append(dict(stream=bus, bytes=size, solo_count=(mean(a) if not direction
                         else a[int(direction < 0)])/n, joint_count=(mean(b) if not direction
                         else b[int(direction > 0)])/n))
    return out


def analyze(result):
    cases = result["cases"]
    if not result["timing_usable"] or tuple(c["arm"] for c in cases) != NAMES:
        raise ValueError("expected matched ten-arm receipt")
    records = {}
    for c in cases:
        records[c["case"]] = dict(pi=score_pi(c), first_head=c["polls"][0]["head"],
                                  first_poll=c["first_poll"], observed=c["guest_count"],
                                  wall=c["wall_count"], post=c["post_count"],
                                  vi=[c["watch"]["vi_in"], c["watch"]["vi_out"]],
                                  min_words=c["min_words"], trace_problems=c["trace"]["problems"])
    data = dict(cases=records, units="Count at 46.875 MHz, decimal MB/s, physical byte addresses",
                trace_usable=result["trace_usable"], paired=[], curves={})
    if not result["trace_usable"] or any(c["trace"]["problems"] for c in cases):
        data["trace_usable"] = False
        return data
    jobs = [sd_jobs(c, result["windows"]) for c in cases]
    for c, rows in zip(cases, jobs):
        records[c["case"]]["sd"] = score_sd(c, rows)
    data["paired"] = [match(cases[j], cases[p], cases[s], jobs[j], jobs[s]) for j,p,s in MATCHES]
    data["curves"] = {k:curve(data["paired"], direction) for k,direction in
                      (("low", -1), ("mid", 0), ("high", 1))}
    return data


def metrics(data):
    arms = list(data["cases"].values())
    m = {"traces_usable":int(data["trace_usable"])}
    for key in ("p64", "j64", "p16", "j16"):
        ps = [r["pi"] for k,r in data["cases"].items() if k.startswith(key+"_")]
        m[key+"_train_MBps"] = mean(p["host_MBps"] for p in ps)
        m[key+"_gap_us"] = mean(mean(p["gap_count"]) for p in ps) / MHZ
    m["pi_requests"] = sum(c["pi"]["requests"] for c in arms if c["pi"])
    m["pi_busy_seen"] = sum(c["pi"]["busy_seen"] for c in arms if c["pi"])
    m["below50_mid"] = sum(len(c["pi"]["under_50_mid"]) for c in arms if c["pi"])
    if data["trace_usable"]:
        m["overlap_dma_ms_min"] = min(p["pi_dma_min"] for p in data["paired"]) / (MHZ*1000)
        m["sd_stops"] = sum(c["sd"]["clock_stops"] for c in arms if c["sd"])
        for key in ("s", "j64", "j16"):
            m[key+"_sd_MBps"] = mean(mean(r["sd"]["post_to_edge_MBps"])
                                      for k,r in data["cases"].items() if k.startswith(key+"_"))
        for row in data["curves"]["mid"]:
            m[row["stream"]+str(row["bytes"])+"_ratio"] = row["joint_count"]/row["solo_count"]
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("comparison", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = analyze(json.loads(args.comparison.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, obj in {"score":report, "tracking-metrics":metrics(report), **{
            "curve-"+k:v for k,v in report["curves"].items()}}.items():
        (args.out / (name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
