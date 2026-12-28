"""Price native rank boundaries in the compact CMD18 continuation pin bench.

The command latency is a controlled intervention. Neither the cost of long
streams on the real card nor the N64 guest's ability to use a gain is assumed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from .paced import schedule
from .replay_run import run
from .replay_score import decode, describe, records
from .traffic import prefix, rank

SERVICE = 17508


def stimuli():
    for d in (288, 420):
        for s in (125, -1):
            yield rank(d, s)
            yield rank(d, s, rank_index=3, release="d-complete")
        yield rank(d, 125, rank_index=3, release="d-complete", phase=373, pause=0)
    pair = prefix("stable213", 124, 126, fill=True)
    yield pair
    # A single-sector gap on the card, same SDRAM destinations and page seam.
    yield replace(pair, name=pair.name+"_gap",
                  writes=(pair.writes[0], pair.writes[1]._replace(lba=pair.writes[1].lba+1)),
                  reads=tuple(r._replace(source=r.source+512) if r.need == 2 else r
                              for r in pair.reads))


def trials():
    for base in stimuli():
        for enabled, paid in ((0, 0), (4, 0), (4, 50), (4, 100)):
            name = f"{base.name}_f{enabled}_{paid}"
            p = replace(base, name=name).check()
            yield base.name, p, schedule(p, 0, [SERVICE]*len(p.writes)), (enabled, paid)


def launch(build, item):
    _, plan, cost, mode = item
    for ext, value in ((".plan", plan.manifest()), (".cost", cost)):
        p = build/(plan.name+ext)
        if p.exists():
            if p.read_text() != value:
                raise ValueError("unexpected replay input")
        else:
            with p.open("x") as f:
                f.write(value)
    return run(build, plan, cost, follow=mode)


def read_chain(plan, text, mode, *, service=None):
    result = decode(plan, text)
    costs = records(text, "RCOST", ("n", "cost"))
    chain, = records(text, "RCHAIN", ("cmds", "stops", "joins", "mode", "retained"))
    events = records(text, "FOLLOW_JOIN", ("head", "cycle"))
    eligible = [i for i, (a, b) in enumerate(zip(plan.writes, plan.writes[1:]), 1)
                if a.sectors >= 2 and b.sectors >= 2 and a.lba+a.sectors == b.lba < 2**32]
    expected = eligible if mode[0] else []
    wanted = [SERVICE]*len(plan.writes) if service is None else service
    if (len(wanted) != len(plan.writes) or costs != [dict(n=i, cost=n) for i,n in enumerate(wanted)]
            or (chain["mode"], chain["retained"]) != mode
            or [e["head"] for e in events] != expected
            or chain["joins"] != len(expected)
            or chain["stops"] + chain["joins"] != len(plan.writes)
            or chain["cmds"] != 2*chain["stops"]):
        raise ValueError(("unexpected command train", plan.name, chain, expected, events))
    return result, dict(**chain, handoffs=events, lba=[w.lba for w in plan.writes])


def score(build, controls):
    raw, cases, pairs, matched = {}, {}, {}, []
    metrics = dict(words=0, jobs=0, requests=0, joins=0, wrong=0, early=0, badgroup=0,
                   sd_bad=0, violations=0, missing_oe=0, empty=0)
    for base, plan, cost, mode in trials():
        text = (build/(plan.name+".log")).read_text()
        result, chain = read_chain(plan, text, mode)
        if not mode[0] and base in controls:
            if result != controls[base]:
                raise ValueError(f"disabled behavior differs from original Image C for {base}")
            matched.append(base)
        raw[plan.name] = dict(**result, chain=chain)
        c = cases[plan.name] = dict(**describe(result), **chain)
        for k in metrics:
            metrics[k] += c[k]
        basecase = cases[base+"_f0_0"]
        if not mode[0]:
            continue
        delta = {k: c[k]-basecase[k] for k in ("first_head", "first_visible", "final_head",
                 "final_visible", "pi_done", "pi_wait", "pi_ticks", "polls", "end")}
        pairs.setdefault(base, {})[str(mode[1])] = delta
        if not chain["joins"] and result != {k: v for k, v in raw[base+"_f0_0"].items()
                                              if k != "chain"}:
            raise ValueError("ineligible handoff changed service")
    if len(matched) != 4:
        raise ValueError("missing exact stock cases")
    metrics.update(cases=len(cases), matched=len(matched))
    for d in (288, 420):
        key = "q4" if d == 288 else "q6"
        last = rank(d, 125, rank_index=3, release="d-complete").name
        first = rank(d, 125).name
        for name, suffix in (("off", "_f0_0"), ("0", "_f4_0"),
                             ("50", "_f4_50"), ("100", "_f4_100")):
            a, b = cases[first+suffix], cases[last+suffix]
            metrics[f"{key}_recut_{name}_pi_done"] = b["pi_done"]-a["pi_done"]
            if name != "off":
                for k in ("final_head", "pi_done", "first_visible"):
                    metrics[f"{key}_follow_{name}_{k}"] = pairs[last][name][k]
    return raw, dict(cases=cases, changes=pairs, identical_to_stock=matched, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("control", type=Path, help="original unmodified joint traffic events.json")
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda row: launch(args.build.resolve(), row), trials()))
        if not all(ok):
            raise RuntimeError("incomplete command replay")
    else:
        raw, summary = score(args.build, json.loads(args.control.read_text()))
        args.out.mkdir(parents=True, exist_ok=True)
        for name, obj in (("events", raw), ("summary", summary)):
            with (args.out/(name+".json")).open("x") as f:
                json.dump(obj, f, separators=(",", ":"))
                f.write("\n")
