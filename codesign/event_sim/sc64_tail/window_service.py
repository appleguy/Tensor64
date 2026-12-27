"""Transfer isolated DAT spans to chip-driven four-cold-expert schedules."""
import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .analyze import check, shape
    from .partition import prices, prepare, replay
    from .phase_chain import average_dat, metrics, residuals
    from .phase_follow import validate
    from .resident_score import compute_profile, groups
else:
    from analyze import check, shape
    from partition import prices, prepare, replay
    from phase_chain import average_dat, metrics, residuals
    from phase_follow import validate
    from resident_score import compute_profile, groups


def isolated_service(capture, sequence, k):
    """Use only the DAT pulse lengths. Ignore the isolated polls and gaps."""
    check(capture["mode"] == "image_c" and capture["timing_usable"] and capture["trace_usable"],
          "need complete recorded service")
    windows = {f["bundle"]: f for f in capture["files"]}
    service = []
    cuts = shape(k)
    for src in sequence:
        check(windows[src]["offset"] == (ord(src)-ord("a")+2)*2448, "different file region")
        pair = [c for c in capture["cases"] if c["source"] == src and c["k"] == k]
        check([c["arm"] for c in pair] == ([0, 3] if k == 144 else [1, 2]) and
              all(c["unit"] == 256 and c["tail"] == cuts[-1] and c["jobs"] == 10
                  for c in pair), "missing matched measurements")
        service.extend(average_dat(pair, 10))
    return prices(cuts, service)


def experiments(prior, isolated, compute):
    controls = groups(compute)
    for name, seq, k, arm in (("tile", "abab", 144, "tile"),
                              ("resident", "abab", 144, "resident"),
                              ("k144", "cdef", 144, "tile"),
                              ("k160", "cdef", 160, "tile")):
        cfg = dict(prior["config"], latencies=isolated_service(isolated, seq, k))
        yield name, k, cfg, compute_profile(controls[arm])


def score(prior, forecast, measured, sequence, matched=None):
    check(measured["mode"] == "image_c" and measured["timing_usable"] and measured["trace_usable"],
          "incomplete active trace")
    check([f["offset"] for f in measured["files"]] == [(ord(c)-ord("a")+2)*2448 for c in sequence],
          "wrong source ordering")
    enabled = dict(measured, cases=[c for c in measured["cases"] if c["watch"]["on"]])
    pairs = ({"tile": (144, ["tile3", "tile4"]), "resident": (144, ["resident1", "resident6"])}
             if sequence == "abab" else
             {"k144": (144, ["k144_0", "k144_3"]), "k160": (160, ["k160_1", "k160_2"])})
    result, flat = {}, {}
    for arm, (k, names) in pairs.items():
        runs = {"isolated": forecast["runs"][arm]}
        if sequence == "abab":
            runs["prior"] = prior["forecasts"][arm]["run"]
            if matched is not None:
                runs["matched"] = matched[arm]
        for source, run in runs.items():
            tag = source+"_"+arm
            r = result[tag] = residuals(run, enabled, k, arm=arm, names=names)
            flat.update({tag+"_"+key: val for key, val in r["metrics"].items()})
    return dict(metrics=flat, scores=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("prior", type=Path, help="independent K144 forecast and CPU dispatch prices")
    p.add_argument("isolated", type=Path, help="six-window card measurements")
    p.add_argument("compute", type=Path, help="unrecorded paired K144 consumer and gate costs")
    p.add_argument("--control", type=Path, help="observed-*.log from resident_chain.sh --score")
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--prepare", action="store_true")
    opts.add_argument("--stream", action="store_true")
    opts.add_argument("--score", nargs=3, metavar=("FORECAST", "OBSERVED", "abab|cdef"))
    args = p.parse_args()
    prior, isolated, compute = [json.loads(path.read_text()) for path in
                                (args.prior, args.isolated, args.compute)]
    runs, flat, configs = {}, {}, {}
    for name, k, cfg, control in experiments(prior, isolated, compute):
        stem = "windows-"+name
        configs[name] = cfg
        if args.score:
            continue
        if args.prepare:
            prepare(args.build, control, "tile", stem+"-", config=cfg)
            continue
        if args.stream:
            lines = []
            for line in sys.stdin:
                lines.append(line.rstrip())
                if line.startswith("SDTAIL_DONE,"):
                    break
        else:
            lines = (args.build/(stem+".log")).read_text().splitlines()
        run = runs[name] = replay(lines, k, control, cfg)
        validate(run, cfg, k, 0, 0)
        flat.update({name+"_"+key: v for key, v in metrics(run).items()})
    if args.prepare:
        return
    if args.score:
        path, capture, sequence = args.score
        check(sequence in ("abab", "cdef"), "unknown expert sequence")
        forecast = json.loads(Path(path).read_text())
        check(forecast["configs"] == configs, "service table differs from the recorded forecast")
        matched = None
        if args.control:
            check(sequence == "abab", "matched controls are for the original two file regions")
            matched = {}
            for arm, cases in groups(compute).items():
                lines = (args.control/("observed-"+arm+".log")).read_text().splitlines()
                run = replay(lines, 144, compute_profile(cases), prior["config"])
                validate(run, prior["config"], 144, 0, 0)
                matched[arm] = run
        result = score(prior, forecast, json.loads(Path(capture).read_text()), sequence, matched)
    else:
        for a, b in (("tile", "resident"), ("k144", "k160")):
            flat[b+"_saving"] = flat[a+"_wall"]-flat[b+"_wall"]
        result = dict(configs=configs, metrics=flat, runs=runs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
