"""Predict the four-expert effect of moving SD command boundaries with the full chip."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

if __package__:
    from .analyze import COUNT_PER_TICK as C, check, shape
    from .analyze_guest import compare, compare_raw
    from .partition import host_costs, prepare, prices, replay
else:
    from analyze import COUNT_PER_TICK as C, check, shape
    from analyze_guest import compare, compare_raw
    from partition import host_costs, prepare, prices, replay

PREFIXES = (144, 160, 176, 204)


def average_dat(cases, n):
    check(len(cases) == 2 and all(c.get("jobs", n) == n for c in cases), "expected two complete timing controls")
    groups = [c["trace"]["jobs"] for c in cases]
    check(all([r["job"] for r in g] == list(range(n)) for g in groups), "wrong descriptor order")
    return [mean(g[j]["dat_ns"] for g in groups) for j in range(n)]


def config(control, compact, isolated, k, direct=False):
    """Carry isolated per-position changes onto the prior active compact run."""
    for sample in (control, compact, isolated):
        check(sample["mode"] == "image_c" and sample["timing_usable"] and sample["trace_usable"],
              "requires complete physical timing and raw intervals")
    base = [c for c in compact["cases"] if c["arm"] == "compact"]
    check(all(c["watch"]["on"] and tuple(c["sectors_per_descriptor"]) == shape(144) for c in base),
          "wrong control layout")
    active = average_dat(base, 40)

    def service(prefix):
        values = []
        for src in ("a", "b"):
            selected = [c for c in isolated["cases"] if c["source"] == src and c["k"] == prefix]
            check(all(c["tail"] == 400-prefix and c["unit"] == 256 for c in selected), "wrong tail")
            values.extend(average_dat(selected, 10))
        return values*2

    spans = service(k)
    if not direct:
        spans = [a+b-c for a, b, c in zip(active, spans, service(144), strict=True)]
    return dict(host_costs(control, "tile", 4), latencies=prices(shape(k), spans))


def metrics(run):
    row = run["summary"]
    return dict(wall=row["total_count"], head=row["d_last_head"], raw=row["raw_end"],
                eligible=row["look_count"], first=run["transfers"][0]["end"],
                last_tail=row["tail_count"], exposed_pi=row["exposed_pi_count"],
                polls=row["polls"], trace_edges=row["trace_changes"], minfill=row["minfill"])


def residuals(run, capture, k, *, arm=None, names=None):
    """Keep the two recorder alignments separate until the final paired mean."""
    if arm is None:
        arm = f"k{k}"
    if names is None:
        idx = PREFIXES.index(k)
        names = [f"{arm}_{idx}", f"{arm}_{7-idx}"]
    pair = [c for c in capture["cases"] if c["arm"] == arm]
    check(len(pair) == 2 and [c["case"] for c in pair] == names and
          all(c["watch"]["on"] and tuple(c["sectors_per_descriptor"]) == shape(k) for c in pair)
          and run["plan"]["partition"] == k, "incorrect case order or shape")
    guest = compare(run, pair)
    raw = compare_raw(run, capture, arm)
    publications = {}
    for c in pair:
        publications[c["case"]] = [
            {key: a[key]-b[key] for key in ("first", "band", "ack_sectors", "head", "start", "end")}
            for a, b in zip(c["publications"], run["publications"], strict=True)]
    deltas = guest["delta"]
    wall = mean(c["total_count"] for c in pair)
    raw_lo, raw_hi = (mean(v[-1]["raw_close"][i] for v in raw.values()) for i in range(2))
    dat = [mean(v[j]["dat_ns"] for v in raw.values())*C/10 for j in range(40)]
    gap = [mean(v[j]["gap_ns"] for v in raw.values())*C/10 for j in range(1, 40)]
    last = deltas["d_last_head"]
    out = dict(wall=wall, wall_delta=deltas["total_count"], wall_spread=abs(pair[0]["total_count"]-pair[1]["total_count"]),
               first_delta=mean(c["first_ready"] for c in pair)-run["transfers"][0]["end"],
               raw_lo=raw_lo, raw_hi=raw_hi, head_delta=last, tail_delta=deltas["tail_count"],
               read_lag_lo=last-raw_hi, read_lag_hi=last-raw_lo, head_mae=guest["head_mae"],
               dat_delta=sum(dat), gap_delta=sum(gap), dat_mae=mean(map(abs, dat)),
               pub_band_misses=sum(p["band"] != 0 for case in publications.values() for p in case),
               launch_misses=sum(len(v) for c in guest["launches"].values() for v in c.values()),
               launches=mean(len(c["launch_ids"]) for c in pair))
    for i, label in enumerate("abcd"):
        out[label+"_dat_delta"] = sum(dat[10*i:10*(i+1)])
        end = 10*i+9
        for side, column in enumerate(("lo", "hi")):
            out[label+"_raw_"+column] = mean(v[end]["raw_close"][side] for v in raw.values())
        out[label+"_head_delta"] = guest["observed_delta"][end]
    return dict(metrics=out, guest=guest, publications=publications, raw=raw)


def score(shift, direct, capture):
    check(capture["mode"] == "image_c" and capture["timing_usable"] and capture["trace_usable"],
          "require clean image C case and trace")
    flat, results = {}, {}
    for tag, forecast in (("shift", shift), ("direct", direct)):
        check(forecast["direct"] == (tag == "direct"), "wrong forecast")
        for k in PREFIXES:
            key = f"{tag}_k{k}"
            entry = results[key] = residuals(forecast["runs"][str(k)], capture, k)
            m, ref = entry["metrics"], results[f"{tag}_k144"]["metrics"]
            m.update(wall_minus_144=m["wall"]-ref["wall"],
                     contrast_error=m["wall_delta"]-ref["wall_delta"])
            flat.update({key+"_"+f: v for f, v in m.items()})
    return dict(metrics=flat, comparisons=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, nargs="?")
    p.add_argument("control", type=Path, nargs="?", help="older paired recorder tile control")
    p.add_argument("compact", type=Path, nargs="?", help="three-layout partition capture")
    p.add_argument("isolated", type=Path, nargs="?", help="standalone K sweep")
    p.add_argument("--score", type=Path, nargs=3, metavar=("SHIFT", "DIRECT", "OBSERVED"),
                   help="score both frozen forecasts against a four-layout physical capture")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--direct", action="store_true", help="use isolated DAT without active adjustment")
    p.add_argument("--stream", action="store_true", help="pass chip output for each K in ascending order")
    args = p.parse_args()
    if args.score:
        print(json.dumps(score(*(json.loads(f.read_text()) for f in args.score)), indent=2))
        return
    if not all((args.build, args.control, args.compact, args.isolated)):
        p.error("expected build, control, compact and isolated paths")
    control, compact, isolated = (json.loads(f.read_text()) for f in (args.control, args.compact, args.isolated))
    control["cases"] = [c for c in control["cases"] if c["arm"] == "tile" and c["watch"]["on"]]
    check(len(control["cases"]) == 2, "missing recorded controls")
    stream = iter(sys.stdin) if args.stream else None
    runs, flat = {}, {}
    for k in PREFIXES:
        name = ("direct" if args.direct else "shift") + str(k)
        cfg = config(control, compact, isolated, k, args.direct)
        if args.prepare:
            prepare(args.build, control, "tile", name+"-", config=cfg)
            continue
        if stream is not None:
            lines = []
            for line in stream:
                lines.append(line.strip())
                if line.startswith("SDTAIL_DONE,"):
                    break
        else:
            lines = (args.build/(name+".log")).read_text().splitlines()
        runs[k] = run = replay(lines, k, control, cfg)
        values = metrics(run)
        values["wall_minus_144"] = values["wall"]-runs[144]["summary"]["total_count"]
        values["raw_minus_144"] = values["raw"]-runs[144]["summary"]["raw_end"]
        flat.update({f"k{k}_{field}": value for field, value in values.items()})
    if runs:
        if stream is not None:
            check(not any(l.startswith(("SD", "GW_")) for l in stream), "unexpected trailing events")
        print(json.dumps(dict(direct=args.direct, metrics=flat, runs=runs), indent=2))


if __name__ == "__main__":
    main()
