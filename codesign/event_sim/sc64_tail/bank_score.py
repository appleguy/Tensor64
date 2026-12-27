"""Predict and score independent dense PI and SD work with paired cart banks.

Use the .238 overlap dense time and the Think search's isolated (.295) rates.
A transfer gate here is the end of the covering raw job. This fixture does
not poll within dense work or issue dependent PI transfers.
"""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean

COUNT_MS = 46_875
ARMS = ("s3_0", "d3_1", "d4_2", "s4_3", "s4_4", "d4_5", "d3_6", "s3_7")
CONTROL = [256, 256, 69]
OPT = [194, 193, 121, 73]
FIELDS = ("wall", "dense", "raw", "first_poll", "observed", "observation_lag",
          "dat", "gap", "visible", "after_dense", "wait", "probe_misses", "clock_stop")


def plan(parts):
    cuts = {3: CONTROL, 4: OPT}[parts]
    return (cuts * 4 + [124]) * 3


def check_capture(capture):
    if not (capture["mode"] == "image_c" and capture["timing_usable"] and capture["trace_usable"]):
        raise ValueError("need an active trace with all descriptor boundaries")


def predict(prior, search):
    """No fitted bank penalty. All costs in ms except job counts and named fields."""
    check_capture(prior)
    base = [r for r in prior["cases"] if r["arm"] == "overlap"]
    if [r["case"] for r in base] != ["overlap1", "overlap2"] or search["selected"]["sectors"] != OPT:
        raise ValueError("expected independent 33-job control and frozen final-miss cuts")
    p = search["prices"]["isolated"]
    dense = mean(c["dense_count"] for c in base) / COUNT_MS
    dense_end = mean(c["dense_end"] for c in base) / COUNT_MS
    first = mean(c["first_poll"] for c in base) / COUNT_MS
    poll_cost = mean(c["polls"][0]["hi"] - c["first_poll"] for c in base) / COUNT_MS
    out = mean(c["after_both"] for c in base) / COUNT_MS
    launch = mean((c["trace"]["dat"]["pulses_ns"][0][0] +
                   mean(c["trace"]["offset_ns"])) for c in base) / 1e6
    result = {}
    for n in (3, 4):
        sectors = plan(n)
        lengths = [(p["command_us"] + size * 512 / p["rate"]) / 1000 for size in sectors]
        gaps = p["gap_us"] * (len(lengths) - 1) / 1000
        raw = launch + sum(lengths) + gaps
        # A 50 us delay between probes, observation price from overlap1/2.
        # No free publication while the dense PI owner is live.
        retries = max(0, ceil((raw - first) / (.050 + poll_cost)))
        head = first + retries * (.050 + poll_cost) + poll_cost
        result[str(n)] = dict(jobs=len(sectors), sectors=sectors, job_dat=lengths,
                              dat=sum(lengths), gap=gaps, launch=launch, raw=raw,
                              visible=sum(lengths) + gaps, dense=dense, dense_end=dense_end,
                              first_poll=first, polls=1+retries, observed=head,
                              observation_lag=head - raw, wall=head + out)
    return dict(units="ms unless named", prices=p, bank_delta_ms=0, prior=result,
                scope="Independent mixed stream, not a dependent route or token")


def release_spans(n, starts, ends):
    """Relative times for bytes needed by each Think matrix, before HEAD/software."""
    boundaries = (194, 387, 508, 581)
    out = []
    for w in range(3):
        for g in range(4):
            begin = w*(4*n+1) + g*n
            row = []
            for limit in boundaries:
                j = 0
                while sum(plan(n)[begin:begin+j+1]) < limit:
                    j += 1
                row.append((ends[begin+j] - starts[begin]) / 1e6)
            out.append(row)
    return out


def measurement(c, forecast):
    name = c["case"]
    n = int(name[1])
    layout = c["layout"]
    sizes = plan(n)
    t = c["trace"]
    jobs = t["jobs"]
    if (layout["sectors_per_window"] * 3 != sizes or layout["jobs"] != len(sizes)
            or layout["bank"] != (2 if name[0] == "d" else 0)
            or t["problems"] or t["full"] or t["lost"] or len(jobs) != len(sizes)
            or [j["job"] for j in jobs] != list(range(len(sizes)))
            or sum(len(b["parts"]) for b in c["dense"]["bands"]) != 114
            or c["first_poll"] < c["dense_end"]):
        raise ValueError(f"{name}: unmatched active run")
    dat = [j["dat_ns"] / 1e6 for j in jobs]
    gaps = [(j["gap_ns"] or 0) / 1e6 for j in jobs]
    starts = [min(a[0], b[0]) for a, b in zip(t["dat"]["pulses_ns"], t["dma"]["pulses_ns"], strict=True)]
    ends = [max(a[1], b[1]) for a, b in zip(t["dat"]["pulses_ns"], t["dma"]["pulses_ns"], strict=True)]
    endpoints = [x/COUNT_MS for x in c["raw_end"]]
    raw = mean(endpoints)
    observed = c["guest_count"]/COUNT_MS
    visible = (ends[-1]-starts[0])/1e6
    # The sum of DAT alone need not cover every DMA edge.
    if abs(visible - sum((e-s)/1e6 for s, e in zip(starts, ends)) - sum(gaps)) > 1e-6:
        raise ValueError(f"{name}: raw edge accounting")
    counts = c["dense"]["counts"]
    actual = dict(wall=c["wall_count"]/COUNT_MS, dense=c["dense_count"]/COUNT_MS, raw=raw,
                  first_poll=c["first_poll"]/COUNT_MS, observed=observed, observation_lag=observed-raw,
                  dat=sum(dat), gap=sum(gaps), visible=visible, after_dense=c["after_dense"]/COUNT_MS,
                  wait=counts["wait"]/COUNT_MS, probe_misses=c["misses"],
                  clock_stop=(t["clock_stop"]["occupied_ns"] or 0)/1e6)
    return dict(case=name, actual=actual, raw_interval=endpoints, polls=c["poll_total"],
                trace_events=t["declared"], job_dat=dat, job_gap=gaps, group_release=release_spans(n, starts, ends),
                residual={k:actual[k]-forecast[k] for k in actual if k in forecast},
                job_residual=[a-p for a,p in zip(dat, forecast["job_dat"], strict=True)])


def contrast(a, b):
    """Mean and both order-specific differences, paired within each half."""
    rows = [{k: x["actual"][k] - y["actual"][k] for k in FIELDS} for x,y in zip(a,b,strict=True)]
    releases = [[mean(rx[j]-ry[j] for rx,ry in zip(x["group_release"],y["group_release"],strict=True))
                 for j in range(4)] for x,y in zip(a,b,strict=True)]
    return dict(by_half=rows, mean={k:mean(r[k] for r in rows) for k in FIELDS},
                release=[mean(v) for v in zip(*releases)])


def score(capture, forecast):
    check_capture(capture)
    if tuple(c["case"] for c in capture["cases"]) != ARMS:
        raise ValueError("bank or cut order changed")
    runs = [measurement(c, forecast["prior"][c["case"][1]]) for c in capture["cases"]]
    groups = {k:[r for r in runs if r["case"].startswith(k)] for k in ("s3", "d3", "s4", "d4")}
    results = {a+"_minus_"+b:contrast(groups[a],groups[b]) for a,b in
               (("d3","s3"), ("d4","s4"), ("s4","s3"), ("d4","d3"))}
    costs = {}
    for arm in ("3", "4"):
        rows = [r for r in runs if r["case"][1] == arm]
        sizes = forecast["prior"][arm]["sectors"]
        for size in sorted(set(sizes)):
            values = [r["job_dat"][i] for r in rows for i,s in enumerate(sizes) if s==size]
            pred = forecast["prior"][arm]["job_dat"][sizes.index(size)]
            costs[f"{arm}_{size}"] = dict(n=len(values), forecast=pred, measured=mean(values),
                                           residual=mean(values)-pred, lo=min(values), hi=max(values))
    return dict(units=forecast["units"], scope=forecast["scope"], runs=runs, contrast=results,
                job_prices=costs, release_points_sectors=[194,387,508,581])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predict", type=Path, help="saved Think search.json, use previous mixed capture")
    mode.add_argument("--score", type=Path, help="saved pre-bench forecast, use bank capture")
    p.add_argument("--metrics", type=Path)
    args = p.parse_args()
    capture = json.loads(args.capture.read_text())
    if args.predict:
        result = predict(capture, json.loads(args.predict.read_text()))
        metrics = {f"cuts{arm}_{key}":value for arm, row in result["prior"].items()
                   for key,value in row.items() if isinstance(value, (int, float))}
    else:
        result = score(capture, json.loads(args.score.read_text()))
        metrics = {f"{arm}_{key}":value for arm, row in result["contrast"].items()
                   for key,value in row["mean"].items()}
        metrics.update({f"dat{key}_ms":row["measured"] for key,row in result["job_prices"].items()})
    if args.metrics:
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
