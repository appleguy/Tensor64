"""Replay a controller under changes in pre-router SD service, without moving pins.

The SD timing mode can change at a window boundary. Demand jobs all use
their original calibrated profile. Each variant is charged its exact
physical-ring replay, the corresponding body's contention and final polling,
plus any nonzero control cost. Service traces are designed sensitivities,
not empirical frequencies. One controller per prompt, no look-ahead.
"""
import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

from . import v6_discovery as d
from .buffer_feedback import Limit, after


# 0 = reference, 1 = +10% service, 2 ms launch, 1% contention,
# 2 = +20% service, 4 ms launch, 2% contention. Phase varies across folds.
PATTERNS = {
    "nominal": (1, (0,)),
    "moderate": (1, (1,)),
    "harsh": (1, (2,)),
    "long": (96, (0,1,2,1)),
    "token": (12, (0,1,2,1)),
    "burst": (4, (0,1,2,1)),
    "alternating": (1, (0,1,2,1)),
    "spike": (1, (0,)*46+(2,)),
}
# (peak, recovery interval, use observed completions directly, allow second)
POLICIES = {
    "fixed8": (8, 0, False, True), "fixed7": (7, 0, False, True),
    "fixed6": (6, 0, False, True), "react8": (8, 32, False, True),
    "noSecond8": (8, 0, False, False), "noSecondReact": (8, 32, False, False),
    **{f"ready{p}":(8,p,True,True) for p in (1,2,4,8,16,32,64)},
    **{f"backoff{p}":(8,p,True,True) for p in (1,2,4)},
}
CONTROL = 128


def trace(pattern, hold, steps, *, layers=d.LAYERS):
    """Every mode is exogenous. An action depends only on previous observations."""
    span, modes = PATTERNS[pattern]
    # Rotate both the order and the first layer affected by a transition.
    return tuple(modes[((k+hold*7)//span+hold) % len(modes)] for k in range(steps*layers))


def actions(settings, modes, windows, *, layers=d.LAYERS, backoff=False):
    peak, probe, direct, _ = settings
    state = Limit(peak)
    if len(modes) % layers:
        raise ValueError("partial token")
    selected = []
    for k, mode in enumerate(modes):
        n = state.count
        selected.append(n)
        if probe:
            visible = windows[mode][k%layers][n]["ready"]
            state = after(state,visible,peak,probe=probe,direct=direct,backoff=backoff)
    return tuple(tuple(selected[i:i+layers]) for i in range(0,len(selected),layers))


def summarize_run(run, plan, prices, modes, fixed, *, named, display=False):
    decision = CONTROL if POLICIES[named][1] else 0
    wall, counts, samples = [], Counter(), []
    missed = drain = useful_seconds = 0
    for step, (layers, charged, offset) in enumerate(zip(run["layers"],run["ticks"],fixed,strict=True)):
        total = charged+offset
        for i,(row,n) in enumerate(zip(layers, plan[step], strict=True)):
            k = step*d.LAYERS+i
            if len(row["requests"]) != n:
                raise ValueError("mismatched issue count")
            landed = prices[modes[k]]
            window = landed["windows"][i][n]
            # Demand, wraps, per-page selection and lookup are already in
            # the normal replay. Replace its pre-router window exactly once.
            total += landed["body"][i][n]-prices[0]["body"][i][n]+decision
            missed += window["ready"] < n
            drain += window["drain"]
            counts[n] += 1
            usable2 = sum(bool(row["mask"] >> j & 1 and a & 1)
                          for j,a in enumerate(row["requests"]))
            useful_seconds += usable2
            if display and k < 96:
                samples.append([modes[k], n, window["ready"], window["drain"],
                                row["mask"].bit_count(),usable2])
        wall.append(total*d.MS)
    return dict(wall=wall, lost=missed, waits=drain, pages=sum(k*v for k,v in counts.items()),
                histogram=dict(counts), second=useful_seconds, useful=run["useful_bytes"],
                unused=run["wasted_bytes"], wraps=run["wraps"],
                memory=run["rdram"]+8*bool(decision), samples=samples)


def one(model, refs, hold, variant, pool, names, scenarios):
    pins, initial = d.control(model, hold, pool, 8)
    fold = model.fold(hold,pins)
    prices = [model.costs(variant+t) for t in d.STRESS]
    windows = [p["windows"] for p in prices]
    result = {key:{} for key in scenarios}
    fixed = refs[pool][variant][hold]
    counts = {key:trace(key,hold,len(fixed)) for key in scenarios}
    # An identical list schedule has exactly the same demand graph. Replay
    # it once, then reprice each requested service timeline, with no reuse
    # across prompt histories or input profiles.
    same = {}
    for pattern in scenarios:
        for name in names:
            config = POLICIES[name]
            selected = actions(config,counts[pattern],windows,backoff=name.startswith("backoff"))
            same.setdefault((selected,config[-1]),[]).append((pattern,name))
    for (selected,allow),uses in same.items():
        plan = dict(initial, counts_by_step=selected, allow_second=allow)
        run = model.replay(fold,plan,variant)
        if run["posted"] != run["observed"] or run["pages"] != d.BUDGETS[pool]:
            raise ValueError("unretired page or moved allocation")
        for pattern,name in uses:
            result[pattern][name] = summarize_run(run,selected,prices,counts[pattern],fixed,
                 named=name,display=hold==0 and pattern in ("token","spike") and
                 name in ("fixed8","react8","ready4","ready8"))
    return result, len(same)


def worker(hold):
    model, refs, variants, pool, names, scenarios = _data
    return {p:one(model, refs, hold, p, pool, names, scenarios) for p in variants}


def statistics(runs):
    wall = [v for r in runs for v in r["wall"]]
    size = len(wall)
    sum_key = lambda name:sum(r[name] for r in runs)
    counts = sum((Counter(r["histogram"]) for r in runs),Counter())
    return dict(**d.summarize(wall), n=size, lost=sum_key("lost"),
                drain_ms=sum_key("waits")*d.MS/size, issue=sum_key("pages")/size,
                useful_mb=sum_key("useful")/size/1e6, unused_mb=sum_key("unused")/size/1e6,
                second_mb=sum_key("second")*d.PI_PAGE_BYTES/size/1e6,
                wraps=sum_key("wraps"), ram=max(r["memory"] for r in runs), histogram=dict(counts),
                samples=runs[0]["samples"],by_prompt=[sum(r["wall"])/len(r["wall"]) for r in runs])


def evaluate(stream, observations, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    if observations is None:
        parser.add_argument("evidence", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pool", choices=d.BUDGETS, default="full_usb")
    parser.add_argument("--media", choices=("r","c","j","prior"), default="r")
    parser.add_argument("--variant", choices=d.PROFILES)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--scenarios", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    args = parser.parse_args(argv)
    if observations is None:
        observations = d.inputs(args.evidence)
    arms,_ = d.read_trace(stream)
    shared = [d.Service(**dict(s,pi={int(k):v for k,v in s["pi"].items()}))
              for s in observations["services"]]
    model = d.Model(list(arms[8,"free"].values()), shared, observations["transport"],
                    media=observations["media"].get(args.media))
    variants = [args.variant] if args.variant else d.PROFILES
    global _data
    _data = model, observations["reference"], variants, args.pool, args.policies, args.scenarios
    folds = list(range(len(model.prompts)))
    if not 1 <= args.workers <= len(folds):
        parser.error("choose a worker count up to the number of folds")
    start = perf_counter()
    if args.workers == 1:
        results = list(map(worker,folds))
    else:
        with get_context("fork").Pool(args.workers) as p:
            results = p.map(worker,folds)
    stats = {}
    for profile in variants:
        stats[profile] = {key:{name:statistics([r[profile][0][key][name] for r in results])
                               for name in args.policies} for key in args.scenarios}
    print(json.dumps(dict(summary=stats, workers=args.workers, seconds=perf_counter()-start,
             pool=args.pool, media=args.media, capacity=d.BUDGETS[args.pool], decision=CONTROL,
             exact_replays=sum(r[v][1] for v in variants for r in results),
             scenarios={k:PATTERNS[k] for k in args.scenarios},
             policies={k:POLICIES[k] for k in args.policies}), separators=(",",":")))


if __name__ == "__main__":
    evaluate(sys.stdin,None,sys.argv[1:])
