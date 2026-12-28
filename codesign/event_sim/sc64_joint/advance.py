"""Replay the paired A12 publication witnesses on the joint SD/SDRAM/PI fixture.

The supplied trace stores [frozen, advanced] under a historical release key.
Verify each arm against the taper888 planner before comparing its bus edges.
All output times are 100 MHz cycles except fields explicitly marked Count.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import bind, check, run_layer, stem
from .ledger_score import ERRORS, load


ARMS = ("frozen", "advanced")
MODES = ("off", "free", "paid")


def equal_work(a, b):
    check((a.number, a.cursor, a.bundle, a.period, a.descriptors, a.fragments) ==
          (b.number, b.cursor, b.bundle, b.period, b.descriptors, b.fragments),
          "changed bytes, price or ownership between arms")

    def fences(layer):
        return [(item, need, jobs, *gates) for kind, item, _, _, need, jobs, _, *gates
                in layer.actions if kind == 0]
    check(fences(a) == fences(b), "changed publication fence")


def select(trace):
    for resident in (1, 6):
        bank = trace[f"retain38/resident{resident}/signed-d/d-complete"]
        for label, number in (("best", 2), ("worst", 0)):
            w = bank[label]
            src = w["layers"][number]
            layers = [bind(row, number, release_mode="taper888") for row in src]
            equal_work(*layers)
            tag = f"r{resident}_{w['id']}_s{w['step']}_l{number}"
            check(w["id"].isalnum() and isinstance(w["step"], int), "unsafe witness label")
            yield tag, src, layers


def edges(src, case):
    sd, pi = case["sd"], case["pi"]
    jobs = src["demand_jobs"]
    data = {k: case["end"][k] for k in
            ("joined", "head", "visible", "active_pi", "joins", "blocked", "polls", "catchup")}
    data["preserved_compute"] = case["end"]["preserved_compute"]
    for r, name in enumerate("ABCD"):
        first = next(i for i, job in enumerate(jobs) if job["rank"] == r)
        d = sd[first]
        data[name+"_posted"] = d["posted"]
        data[name+"_first_rx"] = d["rx_first"]
        data[name+"_first_write"] = d["first"]
        data[name+"_lead"] = d["first"] - d["posted"]
        if first:
            data[name+"_prior_rx_lead"] = sd[first-1]["rx"] - d["posted"]
    i, = [i for i, p in enumerate(src["pi"]) if p["band"] == 95 and p["part"] == 0]
    data["band95_join"] = pi[i]["joined"]
    data["band95_carry"] = int(src["pi"][i]["wire"] is not None)
    leads = [x["rx"]-y["posted"] for x, y in zip(sd, sd[1:])]
    data["minimum_rx_lead"] = min(leads)
    data["late"] = sum(t < 0 for t in leads)
    data["count"] = src["count"]
    return data


def score(build, pairs, modes):
    raw, paired = {}, {}
    metrics = dict(witnesses=len(pairs))
    for tag, src, layers in pairs:
        for mode in modes:
            rows = []
            for arm, source, layer in zip(ARMS, src, layers, strict=True):
                bank = f"taper_{tag}_{arm}"
                name = stem(bank, layer, mode)
                check(name not in raw, "duplicate witness")
                raw[name] = case = load(build, bank, layer, mode)
                rows.append(edges(source, case))
            left, right = rows
            delta = {k: right[k]-left[k] for k in left}
            paired.setdefault(tag, {})[mode] = dict(frozen=left, advanced=right, delta=delta)
            for k in ("D_first_rx", "D_first_write", "band95_join", "joined", "head", "active_pi"):
                metrics[f"{tag}_{mode}_delta_{k}"] = delta[k]
    metrics["cases"] = len(raw)
    for k in ERRORS + ["words", "requests", "jobs", "posts", "joins", "wrap", "visits"]:
        metrics[k] = sum(x["end"][k] for x in raw.values())
    metrics["late"] = sum(p[arm]["late"] for w in paired.values() for p in w.values()
                          for arm in ARMS)
    return dict(observed=raw), dict(metrics=metrics, pairs=paired)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    pairs = list(select(json.loads(args.trace.read_text())))
    build = args.build.resolve()
    if args.run:
        work = [(build, f"taper_{tag}_{arm}", layer, mode)
                for tag, _, layers in pairs for mode in args.modes
                for arm, layer in zip(ARMS, layers, strict=True)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda item: run_layer(*item), work))
        check(all(done), "incomplete paired logs")
        return
    raw, summary = score(build, pairs, args.modes)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
