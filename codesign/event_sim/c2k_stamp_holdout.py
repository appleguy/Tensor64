"""Price a C2K stamp graph without reusing held-out timings.

Read the dated extracted X5TR chain (not guest traffic or a console). The
observable RSP span is opaque: compute, SP DMA, wait and related dispatch are
inseparable in it. No candidate contention is back-applied to PHYS-composite
spans. Emit an external score; do not represent it as circuit validation.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .operation_model import Op, simulate

COUNT = 46_875_000
FIT, HOLD = (0, 1), (2, 3)
PRIMARY = "p5_steady"


def mid(values, default=None):
    return default if not values and default is not None else int(median(values))


def signature(it):
    return it["kind"], it.get("k"), it.get("rk"), it.get("stage")


def fit(case):
    a, b = [case["tokens"][i] for i in FIT]
    keep = [a, b]
    observe = case["loads"]
    arms = [[it for it in t["items"] if it["kind"] != "sd"] for t in keep]
    assert len(arms[0]) == len(arms[1])
    assert [signature(x) for x in arms[0]] == [signature(x) for x in arms[1]]
    items = []
    for x, y in zip(*arms, strict=True):
        z = {k: x[k] for k in ("kind", "k", "rk", "stage") if k in x}
        if x["kind"] == "cpu":
            by = {k: mid([x["by"].get(k,0), y["by"].get(k,0)]) for k in sorted(x["by"].keys() | y["by"].keys())}
            z.update(by=by, dur=sum(by.values()))
        elif x["kind"] == "rsp":
            z["dur"] = mid([x["dur"],y["dur"]])
        items.append(z)
    good_loads = []
    by_rel = {}
    for j in range(10):
        rows = [observe.get(str(t["base"]+j)) for t in keep]
        by_rel[j] = mid([x["L"] for x in rows if x is not None])
        good_loads.extend(x for x in rows if x is not None)
    lags = []
    for token in keep:
        for k in range(1,10):
            old = observe.get(str(token["base"]+k-1))
            new = observe.get(str(token["base"]+k))
            if old and new and new["issue_src"] == 1:
                lags.append(new["issue"]-old["complete"])
    fs = [it for t in keep for it in t["items"] if it["kind"] == "fence"]
    seed = [observe[str(t["base"]+1)]["complete"]-t["beg"] for t in keep if str(t["base"]+1) in observe]
    return dict(items=items, load=by_rel, preload_residual=max(0,mid(seed)),
                pi_isr=max(0,mid(lags,default=0)), fence_cpu=mid([it["dur"] for it in fs if not it["blocked"]],default=0),
                fence_react=max(0,mid([it["after_complete"] for it in fs
                                     if it.get("after_complete") is not None],default=0)),
                durations_fit_samples=len(good_loads))


def predict(p, *, sd_duration=None, sd_after_rsp=12, sd_offset_frac=1):
    ops = []
    stage = Counter()
    stage["rsp_opaque"] = 0
    def op(name, ticks, engine, *deps):
        ops.append(Op(name,ticks,engine,tuple(deps)))
        return name
    main = op("begin",0,"fence")
    op("load00",0,"fence","begin")
    op("load01",p["preload_residual"],"pi","begin")
    releases, rsp_count, inserted = {}, 0, False
    for i,it in enumerate(p["items"]):
        item, what = f"m{i:03d}", it["kind"]
        if what == "cpu":
            stage.update(it["by"])
            if sd_duration is not None and not inserted and rsp_count == sd_after_rsp:
                pre = round(it["dur"]*sd_offset_frac)
                main = op(item+".before_sd",pre,"cpu",main)
                main = op("sd",sd_duration,"pi",main,"load01")
                main = op(item,it["dur"]-pre,"cpu",main)
                stage["sd"] += sd_duration
                inserted = True
            else:
                main = op(item,it["dur"],"cpu",main)
        elif what == "rsp":
            main = op(item,it["dur"],"rsp",main)
            stage["rsp_opaque"] += it["dur"]
            stage[f'rsp:{it["stage"]}'] += it["dur"]
            rsp_count += 1
        elif what == "fence":
            gate = op(item+".visible",p["fence_react"],"fence_delay",f'load{it["k"]:02d}') if it["k"] else "load00"
            armed = op(item+".arm",p["fence_cpu"],"cpu",main)
            main = op(item,0,"fence",armed,gate)
        elif what == "release":
            releases[it["k"]] = main
        else:
            raise ValueError(what)
    for j in range(2,10):
        pre = [f"load{j-1:02d}"]
        if j-3 in releases:
            pre.append(releases[j-3])
        if j == 2 and inserted:
            pre.append("sd")
        delay = op(f"pi_gap{j:02d}",p["pi_isr"],"pi_gap",*pre)
        op(f"load{j:02d}",p["load"][j],"pi",delay)
    assert sd_duration is None or inserted
    result = simulate(ops, slowdown={})
    return result.spans[main].end, stage, result, ops


def check(token,pred,stage):
    actual = Counter()
    for item in token["items"]:
        if item["kind"]=="cpu":
            actual.update(item["by"])
        elif item["kind"]=="rsp":
            actual["rsp_opaque"] += item["dur"]
            actual[f'rsp:{item["stage"]}'] += item["dur"]
        elif item["kind"]=="sd":
            actual["sd"] += item["dur"]
    phys = token["end"]-token["beg"]
    def compare(p,s):
        return {"sim_count":p, "phys_count":s, "sim_ms":p*1000/COUNT, "phys_ms":s*1000/COUNT,
                "signed_pct":(p-s)*100/s if s else None}
    return {"token":token["arg"], "wall":compare(pred,phys),
            "stamped_stage_service":{k:compare(stage[k],v) for k,v in sorted(actual.items())}}


def score(data, *, check_sd=False):
    p = fit(data[PRIMARY])
    y, stg, timeline, ops = predict(p)
    results = {
        "fit_priors_count": {k:v for k,v in p.items() if k != "items"},
        "primary": [check(data[PRIMARY]["tokens"][i],y,stg) for i in HOLD],
        "prediction_ops": [dict(name=x.name,engine=x.engine,ticks=x.ticks,start=timeline.spans[x.name].start,
                                end=timeline.spans[x.name].end,deps=x.deps) for x in ops],
    }
    if check_sd:
        costs = [item["dur"] for t in data["p5_sd8_sched_steady"]["tokens"][:2]
                 for item in t["items"] if item["kind"] == "sd"]
        assert len(costs) == 2
        sd = mid(costs)
        y, stg, _, _ = predict(p,sd_duration=sd)
        results["secondary_sd_hold"] = {
            "scope": "distinct nominal-PWD5 SD-hold control case in same physical capture bundle; the hold hook after 12 submits is structural, not an observed timestamp; timings from steady no-SD and first two SD-sched tokens only",
            "sd_service_count": sd,
            "tokens": [check(t,y,stg) for t in data["p5_sd8_hold_steady"]["tokens"]],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain",type=Path)
    parser.add_argument("--guest-log",type=Path)
    a = parser.parse_args()
    raw=a.chain.read_bytes()
    data=json.loads(raw)
    result = dict(evidence="SIM predictions vs PHYS C2K X5TR stamps",
                  chain_basename=a.chain.name, chain_sha256=sha256(raw).hexdigest(),
                  fit=list(FIT), held_out=list(HOLD), count_hz=COUNT,
                  scope="fit two early primary token windows; later primary tokens are same capture, no held-out times reused")
    result.update(score(data,check_sd=True))
    if a.guest_log:
        result["guest_log_sha256"]=sha256(a.guest_log.read_bytes()).hexdigest()
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
