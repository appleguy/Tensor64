"""Joint cart residency, buffer lifetime and issue search over recorded v6 routes.

One outer prompt is replayed only after ranking the static pages and selecting
a policy on the others. Within the training set, each predictor is compiled
without its evaluation prompt. No speculative bytes become demand inputs until
the router and the legal list completion read agree. The benchmark corpus has
already been inspected. These are repeated folds, not a fresh performance test.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

from . import buffer_search as bs
from .v6_schedule import LAYERS, MS, PI_PAGE_BYTES, Service, memory, profiles, read_trace, summarize
from .v6_window import calibrate
from .v6_search_adapter import Model, METHODS, BUDGETS
from .v6_prefetch import WINDOW

DEFAULT = "resident1"
PROFILES = ("resident1", "resident6")
STRESS = ("", "_10", "_20")


def inputs(root):
    """Reduce accepted component reports to numerical price tables."""
    watch, resident = (json.loads((root / f"chain-resident{k}-measured/comparison.json").read_text())
                       for k in ("-watch", ""))
    services = profiles(watch, resident)
    arms = [r for r in resident["cases"] if r["arm"] == "resident"]
    transport = {s.name:calibrate(c,s) for s,c in zip(services, arms, strict=True)}
    measurements = json.loads((root / "console-cycle-20261227/v6/early-window/measured/score.json").read_text())
    control = json.loads((root / "v6-schedule-20261227/schedule.json").read_text())
    return dict(services=[asdict(s) for s in services], transport=transport, media=measurements["media"],
                reference=reference(control))


def reference(control):
    """Separate the old expert and fixed layer components from the .313 total."""
    out = {}
    for pool in BUDGETS:
        row = control[pool]
        held = {}
        for profile in row["scenarios"]["2448_band"]:
            fixed = []
            for (fold, index), wall, experts in zip(row["steps"], row["original_count"],
                                                  profile["expert_count"], strict=True):
                if fold == len(fixed):
                    fixed.append([])
                if len(fixed[fold]) + 1 != index:
                    raise ValueError("unaligned replay positions")
                fixed[fold].append(wall - experts - WINDOW*LAYERS)
            held[profile["profile"]] = fixed
        out[pool] = held
    return out


def ranking(model, hold):
    scores = [Counter() for _ in range(LAYERS)]
    for j, seq in enumerate(model.prompts):
        if j != hold:
            for s in seq[1:]:
                for counts, keys in zip(scores, s.layers, strict=True):
                    counts.update(keys)
    return sorted((-counts[k], layer, k) for layer, counts in enumerate(scores) for k in range(24))


def select(order, cap, uniform=False):
    out = [0] * LAYERS
    for _, layer, k in (order if uniform else order[:cap]):
        if not uniform or out[layer].bit_count() < cap:
            out[layer] |= 1 << k
    return tuple(out)


def control(model, hold, pool, n, method="table128"):
    return select(ranking(model, hold), BUDGETS[pool]-n), dict(
        pool=pool, counts=[n]*LAYERS, methods=[method if n else "none"]*LAYERS)


def profile(model, refs, hold):
    def timed(fn):
        start = perf_counter()
        result = fn()
        return result, perf_counter()-start
    pool = "full_usb"
    pins, plan = control(model, hold, pool, 7)
    menu, load = timed(lambda: model.costs(DEFAULT))
    fold, build = timed(lambda: model.fold(hold, pins))
    _, train = timed(lambda: [model.fold(j, pins, exclude=hold)
                               for j in range(len(model.prompts)) if j != hold])
    score, replay = timed(lambda: model.replay(fold, plan, DEFAULT))
    return dict(cold_costs=load, one_fold=build, training_6=train, replay=replay,
                steps=len(score["ticks"]), layer0=menu["windows"][0][7]["ready"],
                duration=summarize([(v+fixed)*MS for v, fixed in zip(
                    score["ticks"], refs[pool][DEFAULT][hold], strict=True)]),
                cart=score["pages"], ram=score["rdram"])


def observations_at(model, ranking_order, hold, cap):
    """Local static rank k suffices: prices/slates never consult another layer's pins.

    Slates use a complete route only after its router. Within training, j's
    decisions see tables fitted without j or the outer validation prompt.
    """
    pins = select(ranking_order, cap, uniform=True)
    steps = [step for j in range(len(model.prompts)) if j != hold
             for step in model.fold(j, pins, exclude=hold)["steps"]]
    fees = {m:sum(s["lookup"][m] for s in steps) for m in METHODS}
    rows = []
    for i, pin in enumerate(pins):
        # Per-layer histograms preserve rank correlations (3^4 possibilities).
        # They let the solver price alternate timings without replaying this fold.
        per_method = {m:[[0]*81 for _ in range(9)] for m in METHODS}
        extra = dict.fromkeys(METHODS, 0)
        for s in steps:
            a = s["layers"][i]
            weights = dict(zip(a["keys"], (1,3,9,27), strict=True))
            start = sum(w for k,w in weights.items() if pin & (1 << k))
            per_method["none"][0][start] += 1
            for m in METHODS:
                if m == "none":
                    continue
                code = start
                extra[m] += a["extra"][m]
                for j, page in enumerate(a["slates"][m], 1):
                    code += weights.get(page >> 1, 0)
                    per_method[m][j][code] += 1
        row = {}
        for m, hist in per_method.items():
            for n, freq in enumerate(hist):
                if (m == "none") == (n == 0):
                    if sum(freq) != len(steps):
                        raise ValueError("short slate")
                    row[m,n] = (extra[m], tuple((code, v) for code,v in enumerate(freq) if v))
        rows.append(row)
    return len(steps), fees, rows


def fit_bank(model, order, hold, sizes):
    return {k:observations_at(model, order, hold, k) for k in sizes}


def menus(model, bank, weights, *, gate="band", predictors=METHODS):
    """Compress training demand once, then price scenario-weighted alternatives."""
    terms = [(w,model.costs(v,gate=gate)) for v,w in weights.items()]
    mass = sum(weights.values())
    if mass <= 0 or min(weights.values()) < 0:
        raise ValueError("invalid scenario weights")
    costs = terms[0][1]
    rows, fees, _ = next(iter(bank.values()))
    if costs["base_rdram"]+costs["shared_bytes"]+sum(costs["storage"][m] for m in predictors) > 8<<20:
        raise ValueError("all predictors in this menu must jointly fit")
    setup = [bs.Option(k, mass*fees[k]) for k in predictors if k != "none"]
    prefix = [sum(w*c["prefix"][j] for w,c in terms) for j in range(81)]
    body = [[sum(w*c["body"][i][n] for w,c in terms) for n in range(9)] for i in range(LAYERS)]
    alternatives = [[] for _ in body]
    for k,(count, prices, layers) in bank.items():
        if count != rows or prices != fees:
            raise ValueError("predictor startup changed with pin mask")
        resident = (bs.Lease("cart",-1,LAYERS,k),) if k else ()
        for i,layer in enumerate(layers):
            for (method,n),(extra,hist) in layer.items():
                if method not in predictors:
                    continue
                charge = sum(prefix[code]*f for code,f in hist)
                charge += rows*(body[i][n] + mass*costs["host"][method][n]) + mass*extra
                temp = (bs.Lease("cart",i,i+1,n),) if n else ()
                alternatives[i].append(bs.Option((k,method,n), charge, resident+temp,
                                                 (method,) if n else ()))
    return alternatives, setup, mass*rows


def solve(packed, order, pool, peak=8, *, gate="band"):
    bands, fees, samples = packed
    _, addresses = memory(pool == "bounded_usb")
    r = bs.optimize_windows(bands, "cart", len(addresses), fees, peak_limit=peak)
    location = bs.place(r, {"cart":addresses}, fees, atom_bytes={"cart":PI_PAGE_BYTES})
    pins, counts, methods, offsets = [], [], [], []
    for i,o in enumerate(r.choices):
        k, method, n = o.name
        mask = select(order, k, uniform=True)[i]
        mask_keys = [key for key in range(24) if mask >> key & 1]
        offsets.append(dict(fixed=list(zip(mask_keys, location.get((i,0), ()) if k else (), strict=True)),
                            transient=location.get((i,int(k>0)), ())))
        pins.append(mask)
        counts.append(n)
        methods.append(method)
    plan = dict(pool=pool, counts=counts, methods=methods, gate=gate)
    fit = dict(ticks=r.cost/samples, options=sum(map(len,bands)), transitions=r.transitions,
               retained=r.retained, offsets=offsets)
    return tuple(pins), plan, fit


def training_check(model, hold, pins, plan, weights, estimate):
    total = size = 0
    for j in range(len(model.prompts)):
        if j == hold:
            continue
        inner = model.fold(j, pins, exclude=hold)
        for v,w in weights.items():
            vals = model.replay(inner, plan, v)["menu_ticks"]
            total += w*sum(vals)
            size += w*len(vals)
    if total/size != estimate:
        raise ValueError(f"menu disagrees with replay {total/size} vs {estimate}")
    return size


def fit_test(model, hold):
    order = ranking(model, hold)
    times = [perf_counter()]
    bank = fit_bank(model,order,hold,range(25))
    times.append(perf_counter())
    weights = {"resident1":1,"resident6":1}
    data = menus(model,bank,weights)
    times.append(perf_counter())
    pins, plan, fit = solve(data,order,"full_usb")
    times.append(perf_counter())
    training_check(model, hold, pins, plan, weights, fit["ticks"])
    times.append(perf_counter())
    return dict(fit={k:v for k,v in fit.items() if k!="offsets"}, plan=plan,
                static=list(map(int.bit_count,pins)), timings=[b-a for a,b in zip(times,times[1:])])


def causal_counts(counts, complete, length, *, probe_every=32):
    """Throttle from earlier unsuccessful first HEADs only, with sparse recovery.

    complete(layer, n) is observed only *after* the next list was fixed.
    Slots that go unused stay allocated. No retrospective change to pins.
    """
    peak = max(counts)
    limit = peak
    success = 0
    actions = []
    for step in range(length):
        row = []
        for layer, maximum in enumerate(counts):
            n = min(maximum, limit)
            row.append(n)
            if n:
                if not complete(step, layer, n):
                    limit = max(1, n-1)
                    success = 0
                elif n == limit and limit < peak:
                    success += 1
                    if success == probe_every:
                        limit += 1
                        success = 0
        actions.append(row)
    return actions


def schedule_specs(model, order, hold, bank):
    """Return nested candidates. No outer-fold outcomes enter selection."""
    plans = {}
    for pool in BUDGETS:
        for n in (0, 6, 7, 8):
            bags, plan = control(model, hold, pool, n)
            plans[pool, f"fixed{n}"] = bags, plan, {}
        pins, plan, _ = plans[pool, "fixed8"]
        plans[pool, "oracle8"] = pins, dict(plan, methods=["oracle"]*LAYERS, oracle=True), {}
        plans[pool, "react8"] = pins, dict(plan, adaptive=True), {}
        pins, plan, _ = plans[pool, "fixed7"]
        plans[pool, "react7"] = pins, dict(plan, adaptive=True), {}
        plans[pool, "first_only"] = pins, dict(plan, allow_second=False), {}
    nominal = {k:1 for k in PROFILES}
    broad = {p+t:w for p in PROFILES for t,w in zip(STRESS,(2,1,1))}
    for kind, w, gate in (("joint",nominal,"band"),("stress",broad,"band"),
                          ("fragment",nominal,"fragment")):
        costs = menus(model, bank, w, gate=gate)
        for pool in BUDGETS:
            for peak in ((6,7,8) if kind=="joint" else (8,)):
                pins, plan, fit = solve(costs, order, pool, peak, gate=gate)
                name = kind+str(peak)
                plans[pool, name] = pins, plan, fit
                if kind == "joint" and peak >= 7:
                    plans[pool, "adaptive"+str(peak)] = pins, dict(plan, adaptive=True), fit
    return plans


def assess(model, fold, plan, variant, fixed):
    windows = model.costs(variant, gate=plan.get("gate","band"))["windows"]
    adaptive = plan.get("adaptive",False)
    if adaptive:
        by_step = causal_counts(plan["counts"], lambda _,i,n:windows[i][n]["ready"]==n,
                                len(fold["steps"]))
        plan = dict(plan, counts_by_step=by_step)
    run = model.replay(fold, plan, variant)
    # Conservative decision allowance for a tiny integer limiter. This is a
    # sensitivity, not a compiled controller. Reserve its two words as well.
    decision = 128*LAYERS if adaptive else 0
    steps = [(x+y+decision)*MS for x,y in zip(run["ticks"], fixed, strict=True)]
    instructions = [a for layer in run["layers"] for a in layer]
    count = Counter(len(a["requests"]) for a in instructions)
    return dict(wall=steps, steps=len(steps), pages=run["pages"], ram=run["rdram"]+8*adaptive,
                ring_wraps=run["wraps"], peak=max(a["peak"] for a in instructions),
                ring_cost=(sum(run["ticks"])-sum(run["menu_ticks"]))*MS/len(steps),
                used=run["useful_bytes"], wasted=run["wasted_bytes"],
                issues=dict(count), late=sum(a["late"] for a in instructions),
                retries=sum(windows[i][len(a["requests"])]["drain"]
                            for layer in run["layers"] for i,a in enumerate(layer))*MS/len(steps))


def one_fold(model, refs, hold, *, check=False):
    t = [perf_counter()]
    cpu = process_time()
    order = ranking(model, hold)
    bank = fit_bank(model,order,hold,range(25))
    t.append(perf_counter())
    specs = schedule_specs(model,order,hold,bank)
    t.append(perf_counter())
    if check:
        pins, plan, fit = specs["full_usb","joint8"]
        training_check(model, hold, pins, plan, {k:1 for k in PROFILES},fit["ticks"])
    data = {}
    cache = {}
    for (pool,label), (pins,plan,fit) in specs.items():
        key = pins, plan.get("oracle", False)
        if key not in cache:
            cache[key] = model.fold(hold, pins, oracle=key[1])
        fold = cache[key]
        runs = {}
        for p in PROFILES:
            for tname in STRESS:
                v = p+tname
                runs[v] = assess(model, fold, plan, v, refs[pool][p][hold])
        data.setdefault(pool,{})[label] = dict(pins=pins, plan=plan, fit=fit, runs=runs)
    t.append(perf_counter())
    return dict(hold=hold, data=data, seconds=dict(compile=t[1]-t[0],solve=t[2]-t[1],
                                                 replay=t[3]-t[2],elapsed=t[-1]-t[0],
                                                 cpu=process_time()-cpu))


def combine(results, pool, variant):
    items = {}
    base = None
    for label in results[0]["data"][pool]:
        runs = [r["data"][pool][label]["runs"][variant] for r in results]
        walls = [v for row in runs for v in row["wall"]]
        if label == "fixed0":
            base = walls
        delta = [a-b for a,b in zip(walls,base,strict=True)]
        count = len(walls)
        items[label] = dict(**summarize(walls), delta=summarize(delta), steps=count,
            slower=sum(x>0 for x in delta), slot_peak=max(r["pages"] for r in runs),
            ram=max(r["ram"] for r in runs), late=sum(r["late"] for r in runs),
            ring=max(r["peak"] for r in runs), wraps=sum(r["ring_wraps"] for r in runs),
            ring_ms=sum(r["ring_cost"]*r["steps"] for r in runs)/count,
            drain_ms=sum(r["retries"]*r["steps"] for r in runs)/count,
            useful_mb=sum(r["used"] for r in runs)/count/1e6,
            wasted_mb=sum(r["wasted"] for r in runs)/count/1e6,
            by_prompt=[sum(r["wall"])/r["steps"] for r in runs])
    return items


def run_held(i):
    return one_fold(*_input, i, check=i==0)


def discovery(model, refs, workers, selected):
    global _input
    import multiprocessing as mp
    _input = (model, refs)
    start = perf_counter()
    if workers == 1:
        results = list(map(run_held,selected))
    else:
        # The benchmark host is Linux. Each child inherits read-only prices
        # and trains isolated tables. No route files are written by workers.
        with mp.get_context("fork").Pool(workers) as pool:
            results = pool.map(run_held, selected)
    elapsed = perf_counter()-start
    cpu = sum(r["seconds"]["cpu"] for r in results)
    summary = {pool:{p+t:combine(results,pool,p+t) for p in PROFILES for t in STRESS}
               for pool in BUDGETS}
    return dict(workers=workers, seconds=elapsed, cpu=cpu, occupancy=cpu/(workers*elapsed),
                summary=summary, folds=results)


def evaluate(stream, observations, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    if observations is None:
        parser.add_argument("evidence", type=Path, help="Image C receipt and simulation root")
    parser.add_argument("--media", choices=("prior", "r", "c", "j"), default="r")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--benchmark", action="store_true", help="return throughput and scores only")
    parser.add_argument("--fit-test", action="store_true")
    args = parser.parse_args(argv)
    if observations is None:
        observations = inputs(args.evidence)
    arms, _ = read_trace(stream)
    services = [Service(**dict(row, pi={int(k):v for k,v in row["pi"].items()}))
                for row in observations["services"]]
    model = Model(list(arms[8, "free"].values()), services, observations["transport"],
                  media=observations["media"].get(args.media))
    refs = observations["reference"]
    if args.profile:
        result = profile(model,refs,args.fold or 0)
    elif args.fit_test:
        result = fit_test(model,args.fold or 0)
    else:
        select_folds = [args.fold] if args.fold is not None else list(range(len(model.prompts)))
        if not 1 <= args.workers <= len(select_folds):
            parser.error("choose 1 through the number of folds")
        result = discovery(model, refs, args.workers, select_folds)
        result.update(media=args.media)
        if args.benchmark:
            result["per_fold"] = [r["seconds"] for r in result.pop("folds")]
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    evaluate(sys.stdin, None, sys.argv[1:])
