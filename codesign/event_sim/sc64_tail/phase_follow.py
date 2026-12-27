"""Replay matched ten-job expert windows with the optional SD read-continuation RTL."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

if __package__:
    from .analyze import check, shape
    from .partition import host_costs, prepare, prices, replay
    from .phase_chain import average_dat, metrics, residuals
else:
    from analyze import check, shape
    from partition import host_costs, prepare, prices, replay
    from phase_chain import average_dat, metrics, residuals

PREFIXES = (144, 160)
POLICIES = ((0, 0), (2, 100), (2, 50), (2, 0), (1, 50), (3, 50))


def inputs(receipt, k):
    """Keep per-position host compute and DAT service. No observed HEAD or PI timestamps drive the chip."""
    check(receipt["mode"] == "image_c" and receipt["timing_usable"] and receipt["trace_usable"],
          "requires physical recorded sweep")
    pair = [c for c in receipt["cases"] if c["arm"] == f"k{k}"]
    check(all(c["watch"]["on"] and tuple(c["sectors_per_descriptor"]) == shape(k)
              for c in pair), "wrong four-window shape")
    times = average_dat(pair, 40)
    control = dict(receipt, cases=[dict(c, arm="tile") for c in pair])
    cfg = dict(host_costs(control, "tile", 4), latencies=prices(shape(k), times))
    return control, cfg


def expected_joins(width, mode):
    indices = ((), (2, 4, 6, 8), range(2, 9), range(1, width))[mode]
    return [b*width+i for b in range(4) for i in indices]


def matched_costs(split, k, cut, lat):
    """Extrapolate only the paired DAT excess. The chip already pays inter-command gaps."""
    check(split["mode"] == "image_c" and split["trace_usable"] and split["timing_usable"]
          and [f["offset"] for f in split["files"]] == [4896, 7344], "need complete matched splits")
    check(len(lat) == 40 and cut in (96, 112, 128), "bad width or split")
    excess = {}
    for source in "ab":
        def spans(cut_at):
            pair = [c for c in split["cases"] if (c["source"], c["k"], c["cut"]) == (source, k, cut_at)]
            check(len(pair) == 2 and all(c["jobs"] == (18 if cut_at else 10)
                  and [g["sector"] for g in c["groups"]] == [k+i*256 for i in range(8)]
                  for c in pair), "missing matching split positions")
            return [mean(c["groups"][j]["dat_ns"] for c in pair) for j in range(8)]
        excess[source] = [a-b for a, b in zip(spans(cut), spans(0))]
    # Map the split penalty in the incoming 256-sector region to the cost
    # avoided when that region no longer needs its own CMD18. The default
    # zero-wait continuous block already removes 1,080 ns. A negative
    # remaining delay cannot be implemented by the card model.
    paid = [0]*40
    clips = []
    for i in expected_joins(10, 2):
        target = lat[i]+(1080-excess["abab"[i//10]][i%10-1])/20
        paid[i] = max(0, round(target))
        if target < 0:
            clips.append(dict(job=i, unrepresentable_ns=-target*20))
    return paid, dict(extra_dat_ns=excess, clipped=clips)


def validate(run, cfg, k, mode, pct, retained=None):
    plan = run["plan"]
    check(plan["follow"] == mode and plan["retained"] == pct and
          list(plan["joins"]) == expected_joins(10, mode), "unexpected continuation boundaries")
    for i, (job, n, lat) in enumerate(zip(run["jobs"], shape(k)*4, cfg["latencies"], strict=True)):
        if i in plan["joins"]:
            paid = retained[i] if retained is not None else (lat*pct+50)//100
            expected = n*20940+10+20*paid
        else:
            expected = 22030+(n-1)*20940+20*lat
        check(abs(job["dat_ns"]-expected) <= 20, f"unexpected service for job {i}")


def contrast(run, base):
    row, ref = metrics(run), metrics(base)
    ids, control = set(run["launch_ids"]), set(base["launch_ids"])
    row.update(joins=len(run["plan"]["joins"]), commands=40-len(run["plan"]["joins"]),
               saved=ref["wall"]-row["wall"], raw_saved=ref["raw"]-row["raw"],
               head_saved=ref["head"]-row["head"], added=len(ids-control), lost=len(control-ids))
    return dict(metrics=row, added=sorted(ids-control), lost=sorted(control-ids), run=run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("recorded", type=Path)
    parser.add_argument("--split", type=Path, help="use the isolated matched split observation file")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    receipt = json.loads(args.recorded.read_text())
    split = json.loads(args.split.read_text()) if args.split else None
    stream = iter(sys.stdin) if args.stream else None
    out, flat = {}, {}
    for k in PREFIXES:
        control, cfg = inputs(receipt, k)
        if args.prepare and not split:
            prepare(args.build, control, "tile", f"k{k}-", config=cfg)
            continue
        base = None
        policies = [(0, 0), (2, 96), (2, 112), (2, 128)] if split else POLICIES
        for mode, level in policies:
            calibrated = split and mode
            prices_used = notes = None
            pct = 0 if calibrated else level
            name = f"k{k}-cut{level}" if calibrated else f"k{k}-{mode}-{pct}"
            if calibrated:
                prices_used, notes = matched_costs(split, k, level, cfg["latencies"])
            if args.prepare:
                if calibrated:
                    (args.build/(name+".txt")).write_text("".join(
                        f"{j} {p}\n" for j, p in enumerate(prices_used)))
                continue
            if stream is None:
                lines = (args.build/(name+".log")).read_text().splitlines()
            else:
                lines = []
                for line in stream:
                    lines.append(line.rstrip())
                    if line.startswith("SDTAIL_DONE,"):
                        break
            run = replay(lines, k, control, cfg)
            charges = [tuple(map(int, l.split(",")[1:])) for l in lines if l.startswith("CARRIED_LAT,")]
            check(charges == list(enumerate(prices_used or [])), "unexpected retained cost profile")
            validate(run, cfg, k, mode, pct, prices_used)
            if not mode:
                base = run
            result = out[name] = contrast(run, base)
            if calibrated:
                result["media"] = notes
                result["metrics"]["clipped"] = len(notes["clipped"])
            if not mode:
                result["control"] = residuals(run, receipt, k)
                result["metrics"].update({"control_"+m: v for m, v in result["control"]["metrics"].items()})
            flat.update({name.replace("-", "_")+"_"+key: val for key, val in result["metrics"].items()})
    if not args.prepare:
        if stream is not None:
            check(not any(l.startswith(("GW_", "SD", "FOLLOW")) for l in stream), "extra simulation output")
        print(json.dumps(dict(comparisons=out, metrics=flat), indent=2))


if __name__ == "__main__":
    main()
