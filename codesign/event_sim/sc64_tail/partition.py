"""Replay equal-payload SD cuts through the chip's real list, collector and PI interface."""
import argparse
import json
import sys
from itertools import accumulate
from pathlib import Path
from statistics import mean

if __package__:
    from .analyze import PARTITIONS, COUNT_PER_TICK as C, check, shape
    from .analyze_guest import compare, compare_raw, decode, profile
    from .publication import host_costs, prepare
else:
    from analyze import PARTITIONS, COUNT_PER_TICK as C, check, shape
    from analyze_guest import compare, compare_raw, decode, profile
    from publication import host_costs, prepare

NAMES = ("hybrid", "compact", "aligned")
COST_NS = 14500 * 10 / C


def recut(trace, src, dst):
    """Spread the residual payload time uniformly inside each original job."""
    check(sum(src) == sum(dst) == 2448 and len(src) == len(trace), "incorrect window")
    ends = list(accumulate(src))
    out = []
    lo = 0
    for hi in accumulate(dst):
        payload = sum((t-COST_NS)*max(0, min(b, hi)-max(b-n, lo))/n
                      for n, b, t in zip(src, ends, trace))
        out.append(payload+COST_NS)
        lo = hi
    return out


def prices(lengths, times):
    """Convert DAT spans to 50 MHz card latency, leaving the payload clocked by RTL."""
    check(len(times) == 4*len(lengths), "incomplete DAT table")
    ticks = [round((t - 22030 - (n-1)*20940)/20) for n, t in zip(lengths*4, times)]
    check(all(0 < p <= 100000 for p in ticks), "unrepresentable descriptor price")
    return ticks


def configs(control, measured):
    for capture in (control, measured):
        check(capture["mode"] == "image_c" and capture["trace_usable"] and capture["timing_usable"],
              "need complete physical captures")
    controls = dict(control, cases=[c for c in control["cases"] if c["arm"] == "tile" and c["watch"]["on"]])
    check(len(controls["cases"]) == 2, "expected two recorded tile controls")
    baseline = [mean(c["trace"]["jobs"][j]["dat_ns"] for c in controls["cases"]) for j in range(44)]
    config = host_costs(controls, "tile", 4)
    for i, (name, lengths) in enumerate(zip(NAMES, PARTITIONS)):
        first, held = [c for c in measured["cases"] if c["arm"] == name]
        for c in (first, held):
            check(c["watch"]["on"] and tuple(c["sectors_per_descriptor"]) == lengths
                  and [j["sectors"] for j in c["trace"]["jobs"]] == list(lengths)*4,
                  "physical descriptor mismatch")
        check(first["case"] == name+str(i) and held["case"] == name+str(5-i), "wrong arm order")
        shared = [v for off in range(0, 44, 11)
                  for v in recut(baseline[off:off+11], PARTITIONS[0], lengths)]
        direct = [j["dat_ns"] for j in first["trace"]["jobs"]]
        for mode, times in (("shared", shared), ("forward", direct)):
            yield mode+"-"+name, i, controls, dict(config, latencies=prices(lengths, times)), held


def replay(lines, i, controls, config):
    expected = [f"GUEST_LAT,{j},{t}" for j, t in enumerate(config["latencies"])]
    check([s for s in lines if s.startswith("GUEST_LAT,")] == expected, "different media profile")
    check(f"GW_PLAN,1,5000,{config['poll']},{config['turn']},0" in lines and
          f"GUEST_WORK,{config['work']}" in lines, "unexpected CPU overhead")
    run = decode(lines, list(profile(controls, "tile")))
    plan = run["plan"]
    check(plan.get("partition", 0) == i and plan["jobs"] == 4*len(shape(i)) and
          plan["pi_gap"] == 450 and plan["scale"] == 32 and not run["summary"]["barrier"],
          "wrong chip run")
    return run


def score(lines, i, controls, config, held):
    run = replay(lines, i, controls, config)
    residual = compare(run, [held])
    raw = compare_raw(run, dict(trace_usable=True, cases=[held]), NAMES[i])[held["case"]]
    summary = run["summary"]
    ids = residual["launches"][held["case"]]
    elapsed = summary["total_count"]
    lo, hi = raw[-1]["raw_close"]
    metrics = dict(wall=elapsed, wall_residual=held["total_count"]-elapsed,
                   first_ready=run["transfers"][0]["end"],
                   first_residual=held["first_ready"]-run["transfers"][0]["end"],
                   raw_end=summary["raw_end"], raw_lo=lo, raw_hi=hi,
                   post_raw_lo=raw[-1]["observed"]-hi, post_raw_hi=raw[-1]["observed"]-lo,
                   head_residual=raw[-1]["observed"], head_mae=residual["head_mae"],
                   dat_residual=sum(x["dat_ns"] for x in raw)*C/10,
                   gap_residual=sum(x["gap_ns"] for x in raw[1:])*C/10,
                   prefixes=summary["look_count"], added=len(ids["added"]), missed=len(ids["missing"]),
                   exposed_pi=summary["exposed_pi_count"], floor_fill=summary["minfill"],
                   trace_edges=summary["trace_changes"])
    return dict(held=held["case"], metrics=metrics, prediction=run, residual=residual, raw=raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("physical", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--stream", action="store_true",
                        help="read complete chip logs from stdin in partition.sh order")
    args = parser.parse_args()
    control = json.loads(args.control.read_text())
    physical = json.loads(args.physical.read_text())
    runs = {}
    streamed = {}
    if args.stream:
        check(not args.prepare, "a prepared sweep must finish before scoring")
        logs = sys.stdin.read().split("SDTAIL_DONE,")
        check(len(logs) == 7, "need six complete chip runs")
        order = [m+"-"+n for m in ("shared", "forward") for n in NAMES]
        for j, label in enumerate(order):
            body = logs[j] if j == 0 else logs[j].partition("\n")[2]
            streamed[label] = (body + "SDTAIL_DONE," + logs[j+1].partition("\n")[0]).splitlines()
    for name, i, controls, config, held in configs(control, physical):
        if args.prepare:
            prepare(args.folder, controls, "tile", name+"-", config=config)
        else:
            lines = streamed[name] if args.stream else (args.folder/(name+".log")).read_text().splitlines()
            runs[name] = score(lines, i, controls, config, held)
    if runs:
        metrics = {name.replace("-", "_")+"_"+k: v for name, run in runs.items()
                   for k, v in run["metrics"].items()}
        print(json.dumps(dict(runs=runs, metrics=metrics), indent=2))


if __name__ == "__main__":
    main()
