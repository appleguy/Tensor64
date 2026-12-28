"""Replay the SC64 joint guest's SD recording mode and read its buffer via PI.

Use identical control writes, with recording off and on. Compare every
captured word and all pre-readback traffic against the release fixture.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from .ledger import check
from .replay_run import run
from .replay_score import decode, records
from .run import read_log
from .traffic import plans


CASES = ("fill_stable213_125_126", "q4_s125_p0_w1000_s0", "q6_s83_p0_w1000_s0",
         "joint64", "joint16", "legacy2448")


def trace(text, mode):
    status, = records(text, "TRSTATUS", ("mode", "status"))
    words = records(text, "TRWORD", ("index", "kind", "ticks", "value"))
    check(mode in (0, 11) and status["mode"] == mode and
          status["status"] == (0x8800 if mode else 0x0800)+2*len(words)
          and len(words) < 2560, "bad recorder state or length")
    if not mode:
        check(not words, "inactive trace wrote events")
        return []
    for i, w in enumerate(words):
        check(w["index"] == i and w["kind"] in (0, 4, 5) and 0 <= w["ticks"] <= 8191
              and 0 <= w["value"] <= 65535, "unexpected event")
        if w["kind"] == 0:
            check(not w["value"], "invalid time pad")
        if w["kind"] == 5:
            check(w["value"] < 8, "SD error or invalid state")
    check([w["value"] for w in words if w["kind"]==4] == [0, 0x6201, 0x6202],
          "missing guest markers")
    check(any(w["kind"] == 5 for w in words), "no SD transition")
    return words


def activity(words):
    states = [w["value"] for w in words if w["kind"] == 5]
    def edges(mask):
        return sum(not (a & mask) and bool(b & mask) for a,b in zip([0]+states, states))
    return dict(events=len(words), markers=sum(w["kind"]==4 for w in words),
                time_only=sum(w["kind"]==0 for w in words), states=len(states),
                dat=edges(2), dma=edges(1), clock_stop=edges(4))


def case(build, stimulus, mode, execute):
    plan = replace(stimulus, name=stimulus.name+f"_capture{mode}").check()
    source = build/(plan.name+".plan")
    if execute and not source.exists():
        with source.open("x") as f:
            f.write(plan.manifest())
    check(source.read_text() == plan.manifest(), "changed replay plan")
    if execute:
        return run(build, plan, capture=mode)
    text = read_log(build/(plan.name+".log"), "REPLAY_OK")
    return dict(bus=decode(plan, text), trace=trace(text, mode))


def score(builds, stimuli):
    check(len(builds) >= 2 and len({b.name for b in builds}) == len(builds),
          "use a reference and separately named builds")
    observed, rows, metrics = {}, {}, {}
    for stimulus in stimuli:
        name = stimulus.name
        ref = None
        for build in builds:
            result = {}
            for mode in (0,11):
                result[mode] = rec = case(build,stimulus,mode,False)
                observed[f"{build.name}_{name}_{mode}"] = rec
            check(result[0]["bus"] == result[11]["bus"],
                  f"{name} traffic changed during recording in {build.name}")
            if ref is None:
                ref = result
            check(result == ref, f"{name} trace or traffic changed for {build.name}")
        record = ref[11]
        row = activity(record["trace"])
        row.update(jobs=len(stimulus.writes), requests=len(stimulus.reads),
                   halfwords=record["bus"]["end"]["words"])
        rows[name] = row
    for key in ("events","markers","time_only","states","dat","dma","clock_stop",
                "jobs","requests","halfwords"):
        metrics["per_build_"+key] = sum(r[key] for r in rows.values())
    metrics.update(cases=len(observed), builds=len(builds), pairs=len(stimuli)*len(builds),
                   peak_events=max(r["events"] for r in rows.values()),
                   trace_matches=len(stimuli)*(len(builds)-1))
    return observed, dict(metrics=metrics, cases=rows, reference=builds[0].name)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("build", type=Path, nargs="+")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--only", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    all_plans = plans(json.loads(args.comparison.read_text()))
    stimuli = [all_plans[name] for name in args.only]
    builds = [b.resolve() for b in args.build]
    if args.run:
        jobs = [(b,s,m,True) for s in stimuli for b in builds for m in (0,11)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda job: case(*job), jobs))
        check(all(ok), "incomplete recorder replay")
        return
    raw, result = score(builds,stimuli)
    args.out.mkdir(exist_ok=True, parents=True)
    for filename, data in (("events",raw),("summary",result)):
        with (args.out/(filename+".json")).open("x") as f:
            json.dump(data, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
