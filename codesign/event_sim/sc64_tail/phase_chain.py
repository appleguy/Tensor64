"""Predict the four-expert effect of moving SD command boundaries with the full chip."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

if __package__:
    from .analyze import check, shape
    from .partition import host_costs, prepare, prices, replay
else:
    from analyze import check, shape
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("control", type=Path, help="older paired recorder tile control")
    p.add_argument("compact", type=Path, help="three-layout partition capture")
    p.add_argument("isolated", type=Path, help="standalone K sweep")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--direct", action="store_true", help="use isolated DAT without active adjustment")
    p.add_argument("--stream", action="store_true", help="pass chip output for each K in ascending order")
    args = p.parse_args()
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
