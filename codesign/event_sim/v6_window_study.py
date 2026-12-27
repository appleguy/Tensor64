"""Re-evaluate frozen prefetch policies after lowering the fixed c128 body and ring."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

from .v6_search_adapter import load, BUDGETS
from .v6_prefetch import MS, WINDOW
from .v6_schedule import LAYERS, PAGE, PI_PAGE_BYTES, summarize
from .v6_window import attention, window, TICKS


def micro(model):
    """Reserve eight slots, vary actions using only the preceding observed HEAD."""
    train = Counter((layer,k) for seq in model.prompts[2:] for step in seq[1:]
                    for layer, group in enumerate(step.layers) for k in group)
    masks = [0]*LAYERS
    for i, k in sorted(train, key=lambda k:(-train[k],k))[:69]:
        masks[i] |= 1 << k
    fold = model.fold(0, tuple(masks), exclude=1)
    methods = ["freq","prev","recent","table32","table128","none"]*2
    maxima = [4,5,6,8,7,0]*2
    variant = "resident1_10"
    costs = model.costs(variant)
    steps = []
    for step in fold["steps"]:
        choices = []
        previous_ok = True
        for i, cap in enumerate(maxima):
            n = cap if previous_ok else min(6,cap)
            choices.append(n)
            observed = costs["windows"][i][n]
            previous_ok = observed["ready"] == n
        steps.append(choices)
    plan = dict(pool="full_usb", methods=methods, counts=maxima, counts_by_step=steps, first=61)
    result = model.replay(fold,plan,variant)
    for index, step in enumerate(fold["steps"]):
        # Independent menu decoding from packed actions and actual keys.
        total = sum(step["lookup"][method] for method in set(methods) if method!="none")
        for i,row in enumerate(step["layers"]):
            method, n = methods[i], steps[index][i]
            requested = set(row["slates"][method][:n])
            code = 0
            for rank, key in enumerate(row["keys"]):
                pinned = (masks[i] >> key) & 1
                length = pinned + (key*2 in requested) + (key*2+1 in requested)
                code += length*3**rank
            total += costs["prefix"][code]+costs["body"][i][n]+costs["host"][method][n]
            if n:
                total += row["extra"][method]
        if total != result["menu_ticks"][index]:
            raise ValueError("decoded action prices differ")
    return dict(variant=variant, fold=0, excluded=1, masks=masks, plan=plan, **result)


def panels(model, control, pool, n):
    maps = control[pool]["pin_maps"]
    for i, record in enumerate(maps):
        masks = [0]*LAYERS
        for layer,key,_ in record[str(PAGE)][:BUDGETS[pool]-n]:
            masks[layer] |= 1 << key
        yield model.fold(i,tuple(masks))


def cases(model, pool, n, folds, profile, allow_second=True):
    plan = dict(pool=pool, counts=[n]*LAYERS, methods=["table128" if n else "none"]*LAYERS,
                allow_second=allow_second)
    totals, menus, codes = [], [], []
    wraps = split = peak = hits = misses = 0
    for fold in folds:
        run = model.replay(fold, plan, profile)
        totals.extend(run["ticks"])
        menus.extend(run["menu_ticks"])
        wraps += run["wraps"]
        hits += run["useful_bytes"]
        misses += run["wasted_bytes"]
        for token in run["layers"]:
            codes.append([r["code"] for r in token])
            peak = max(peak, max(r["peak"] for r in token))
            split += sum(len(r["prefetch"])>1 for r in token)
    return dict(ticks=totals, menu=menus, wraps=wraps, prefetch_wraps=split, peak=peak,
                codes=codes, useful_bytes=hits, wasted_bytes=misses)


def score(totals, base, fixed, shift=0):
    elapsed = [(t+shift+f)*MS for t,f in zip(totals,fixed,strict=True)]
    gain = [(b-t-shift)*MS for b,t in zip(base,totals,strict=True)]
    return dict(elapsed_ms=summarize(elapsed), gain_ms=mean(gain),
                worst_gain_ms=min(gain), slower=sum(g<0 for g in gain))


def study(model, control, original, placement):
    report = dict(transport=model.transport, origin="7a3d067f2", media=model.media,
                  micro=micro(model), schedules={})
    for j,(profile,service) in enumerate(model.services.items()):
        fees = model.costs(profile)
        if fees["prefix"] != placement["wall_table"][j]:
            raise ValueError("81 frozen demand prices changed")
        held = [attention(i, model.transport[profile], host_qk=True) for i in range(LAYERS)]
        report["schedules"][profile] = dict(
            fixed_count=sum(p["count"] for p in fees["attention"]),
            held_qk_av_count=sum(p["count"] for p in held),
            plan=fees["attention"], windows=fees["windows"],
            checkpoint=[[window(service,p,n,TICKS[0],early=True,
                                endpoints=model.media.get(profile,{}).get(str(n)))
                         for n in range(9)] for p in fees["attention"]])
    for pool in BUDGETS:
        old = control[pool]
        result = report[pool] = {p:{} for p in model.services}
        references = {}
        for n in (0,6,7,8):
            folds = list(panels(model,control,pool,n))
            for j,profile in enumerate(model.services):
                costs = model.costs(profile)
                data = cases(model,pool,n,folds,profile)
                fixed = [a-b-LAYERS*WINDOW for a,b in zip(old["original_count"],
                         old["scenarios"]["2448_band"][j]["expert_count"],strict=True)]
                if not n:
                    references[profile] = data["ticks"]
                if n == 7:
                    frozen = original[pool]["table128_7"]["rows"]
                    if data["codes"] != [r["codes"] for r in frozen]:
                        raise ValueError("frozen codes differ")
                base = references[profile]
                predicted = data.pop("menu")
                data.pop("codes")
                data["menu_residual_ms"] = (mean(data["ticks"])-mean(predicted))*MS
                data["actual"] = score(data["ticks"],base,fixed)
                data["scenarios"] = {}
                for suffix in ("","_10","_20"):
                    variant = model.costs(profile+suffix)
                    shift = sum(v[n]-c[n] for v,c in zip(variant["body"],costs["body"]))
                    rows = [w[n] for w in variant["windows"]]
                    data["scenarios"][suffix or "nominal"] = dict(
                        **score(data["ticks"],base,fixed,shift),
                        blocked_ms=sum(w["blocked"] for w in rows)*MS,
                        drain_ms=sum(w["drain"] for w in rows)*MS,
                        late_jobs=sum(w["late"] for w in rows),
                        pressure_ms=sum(w["pressure"] for w in rows)*MS)
                if n:
                    forecast = original[pool][f"table128_{n}"]["profiles"][j]["scenarios"]["nominal"]
                    archived = old["scenarios"]["256_band"][j]["expert_count"]
                    if not model.media:
                        for index, (m,b,g) in enumerate(zip(predicted,archived,forecast["gains_ms"],strict=True)):
                            aligned = m - sum(layer["count"] for layer in costs["attention"]) - LAYERS*n*model.remap
                            if abs((b-aligned)*MS-g)>1e-7:
                                raise ValueError(f"frozen plan differs at {index}")
                    data["vs_frozen_ms"] = data["actual"]["elapsed_ms"]["mean"]-forecast["elapsed_ms"]["mean"]
                    data["switch_break_even_ms_per_layer"] = data["actual"]["gain_ms"]/LAYERS
                    fallback = cases(model,pool,n,folds,profile,allow_second=False)
                    data["first_only"] = dict(**score(fallback["ticks"],base,fixed),
                                              wasted_bytes=fallback["wasted_bytes"])
                result[profile][n] = data
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--media", type=Path, help="optional raw cumulative Count by service and list size")
    args = parser.parse_args()
    media = json.loads(args.media.read_text()) if args.media else None
    with sys.stdin if args.trace == "-" else open(args.trace) as stream:
        model = load(stream,args.evidence, media=media)
    def read(path):
        return json.loads((args.evidence/path).read_text())
    print(json.dumps(study(model, read("v6-schedule-20261227/schedule.json"),
                            read("v6-prefetch-20261227/table.json"),
                            read("v6-placement-20261227/placement.json"))))


if __name__ == "__main__":
    main()
