"""Measure CMD18 continuation on the same mixed A12 b01 staging schedules.

Use the original off observations, including the first layer shared by both
policies. Model file-sector adjacency only. Card timings are sensitivities.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import check, run_layer, stem
from .ledger_score import ERRORS, load
from .prefetch import select
from .projection_control import demand

POLICIES = ("wide4", "aligned-fused")
MODES = ("off", "paid", "half", "free")


def split_boundaries(data, early):
    sd = data["sd"]
    counts = dict(early_links=0, demand_links=0, adjacent=0, timely=0,
                  linked_wraps=0, potential_ticks=0, early_ticks=0)
    for i, (x, y) in enumerate(zip(sd, sd[1:]), 1):
        adjacent = x["lba"] + x["sectors"] == y["lba"]
        counts["adjacent"] += adjacent
        counts["timely"] += adjacent and y["posted"] <= x["rx"]
        if x["carried"]:
            check(i != early and adjacent and y["posted"] <= x["rx"],
                  "carry crossed an unobserved or nonconsecutive boundary")
            counts["early_links" if i < early else "demand_links"] += 1
            counts["linked_wraps"] += x["slot"] == 63
            # 20 ns SD clocks. This is the nominal successor charge before
            # any phase rounding or controller timing, not an observed gain.
            counts["potential_ticks" if i > early else "early_ticks"] += 2*y["price"]
    check(not sd[-1]["carried"] and counts["early_links"]+counts["demand_links"]
          == data["end"]["joins"], "missing CMD18 handoff")
    return counts


def measure(data, layer):
    n = layer.early
    final = data["end"]
    early_end = data["sd"][n-1]
    first, second = data["posts"][:2]
    read = data["reads"][0]
    check(second["start"] >= early_end["visible"] and
          all(p["joined"] <= read["start"] if p["rank"]==4 else
              p["issue"] >= early_end["visible"] and p["seen"] >= n for p in data["pi"]),
          "unobserved ownership")
    result = split_boundaries(data, n)
    budget = demand(data, layer)
    result.update(early_head=early_end["head"]-first["end"],
                  first_poll=read["start"]-first["end"],
                  margin=read["start"]-early_end["head"],
                  early_seen=early_end["visible"]-first["end"],
                  lost_fence=int(read["seen"] < n), demand_start=second["start"]-first["end"],
                  final_head=final["head"]-first["end"], joined=final["joined"]-first["end"],
                  floor=final["minimum"], polls=final["polls"], posts=final["posts"],
                  stops=final["stops"], wrap=final["wrap"], active_pi=final["active_pi"],
                  pi_bytes=final["words"]*2, sd_bytes=final["sd_bytes"])
    result.update({"demand_"+k:v for k,v in budget.items()})
    check(result["joined"] == result["demand_start"]+result["demand_total"],
          "demand interval mismatch")
    return result


def interaction(wide_off, aligned_off, wide_on, aligned_on):
    """Positive means less of the software saving survives with continuation."""
    base = aligned_off-wide_off
    change = aligned_on-wide_on
    return dict(software_off=base, software_on=change, overlap=change-base)


def studies(root, build, source):
    layers = select(root, range(12), aligned=True)
    for tag, (layer, _) in layers.items():
        if tag.startswith("fixed_") and layer.number != 0:
            continue
        bank = f"prefetch_{tag}_mixed"
        original = source[stem(bank, layer, "off")]
        check(load(build, bank, layer, "off") == original, "changed original pin observations")
        yield tag, layer, bank, original


def score(build, tasks):
    rows, raw, metrics = {}, {}, {}
    for tag, layer, bank, original in tasks:
        row = rows[tag] = {}
        row["off"] = measure(original, layer)
        for mode in MODES[1:]:
            name = stem(bank, layer, mode)
            case = raw[name] = load(build, bank, layer, mode)
            row[mode] = measure(case, layer)
            for k in ("wrap","pi_bytes","sd_bytes","posts","adjacent","demand_requests"):
                check(row["off"][k] == row[mode][k], f"changed {k}")
            check([(p["rank"],p["source"],p["ack"],p["size"]) for p in case["pi"]] ==
                  [(p["rank"],p["source"],p["ack"],p["size"]) for p in original["pi"]],
                  "different PI data or ACK")
    metrics.update(new_cases=len(raw), controls=len(rows))
    for k in ERRORS+["words","visits","jobs","requests","wrap","joins"]:
        metrics[k] = sum(d["end"][k] for d in raw.values())
    totals = {}
    for policy in POLICIES:
        tally = totals[policy] = {}
        group = [rows["fixed_00"]]+[rows[f"{policy}_{i:02}"] for i in range(1,12)]
        for mode in MODES:
            active = [r[mode] for r in group]
            block = tally[mode] = {k:sum(r[k] for r in active) for k in active[0]
                                   if k not in ("floor", "margin")}
            for k in ("floor", "margin"):
                block[k] = min(r[k] for r in active)
            for k in ("joined","early_head","early_seen","final_head","demand_wait",
                      "demand_catchup","active_pi"):
                block["delta_"+k] = block[k]-tally["off"][k]
            block["slower"] = sum(r[mode]["joined"] > r["off"]["joined"] for r in group)
            for k,v in block.items():
                metrics[f"{policy}_{mode}_{k}"] = v
    interactions = {}
    for mode in MODES[1:]:
        def delta(a, b):
            return interaction(a["off"]["joined"], b["off"]["joined"],
                               a[mode]["joined"], b[mode]["joined"])
        group = interactions[mode] = {"total":delta(*(totals[p] for p in POLICIES))}
        for i in range(1,12):
            group[str(i)] = delta(*(rows[f"{p}_{i:02}"] for p in POLICIES))
        for k,v in group["total"].items():
            check(v == sum(group[str(i)][k] for i in range(1,12)), "incorrect shared layer")
            metrics[f"{mode}_{k}"] = v
    return dict(observed=raw), dict(metrics=metrics, totals=totals, layers=rows,
                                    interaction=interactions)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "build", "observed", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    build = args.build.resolve()
    obs = json.loads(args.observed.read_text())["observed"]
    tasks = list(studies(args.root.resolve(), build, obs))
    check(len(tasks)==23, "incomplete policy pair")
    if args.run:
        work = [(build, bank, layer, mode) for _,layer,bank,_ in tasks for mode in MODES[1:]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda args: run_layer(*args), work))
        check(all(done), "incomplete carry sweep")
        return
    raw, summary = score(build, tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
