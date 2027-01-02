"""How much longer CPU work takes beside transfers, by kind of work: measured on the console and simulated by events, side by side.

    beside.py OUT.json CONSOLE_LOG FORECAST.csv [FORECAST.csv ...] [--lines TRACES.json.gz MEMORY_RUN]

OUT["added"] holds, for each timed piece of CPU work, its time alone and what three loads add: a cartridge transfer all through it
(bus), the RSP moving data all through it (rsp), and the two together (both). Two are not the sum of each. A price in
console.json names the pieces it is like, and how many of each; `shares` turns those into added time per unit of its own.
OUT["lines"] holds the cache lines each piece reads from RDRAM and writes back, counted from its recorded memory accesses.
The simulator's column may replace the console's once its forecasts pass; then work never timed on the console is covered too.
"""
import argparse, csv, gzip, json, sys
from pathlib import Path

LOADS = {"bus": "bus", "rsp": "rsp full", "both": "bus+rsp full"}
MICROSECOND = 46.875                                  # Count ticks


def table(rows):
    """{piece: {"alone": us, "bus": added us, "rsp": ..., "both": ...}} of (name, a, b, load, ticks) rows, cold."""
    ticks = {}
    for name, a, b, load, count in rows:
        ticks.setdefault(f"{name} {a}", {})[load] = float(count) / MICROSECOND
    return {name: {"alone": round(row["alone"], 2), **{key: round(row[load] - row["alone"], 2) for key, load in LOADS.items()}}
            for name, row in ticks.items() if {"alone", *LOADS.values()} <= set(row)}


def console(log):
    for line in Path(log).read_text(errors="replace").splitlines():
        at = line.find("CPU7,PART,")
        if at >= 0:
            _, _, name, a, b, load, heat, _, _, ticks, *_ = line[at:].split(",")
            if heat == "cold":
                yield name, a, b, load, ticks


def forecast(path):
    with open(path) as file:
        for row in csv.DictReader(file):
            if row["probe"] == "7" and row["heat"] == "cold":
                yield row["name"], row["a"], row["b"], row["load"], row["model_ticks"]


def shares(like, pieces):
    """{"bus": share of its own time, "rsp": ..., "both": ...} for work made of `like` = {piece: how many}."""
    if missing := sorted(set(like) - set(pieces)):
        raise KeyError(f"never timed beside transfers: {', '.join(missing)}")
    alone = sum(count * pieces[name]["alone"] for name, count in like.items())
    return {load: max(0., sum(count * pieces[name][load] for name, count in like.items()) / alone) for load in LOADS}


def lines(like, pieces, counted):
    """(refills, write-backs) per us of work made of `like`."""
    alone = sum(count * pieces[name]["alone"] for name, count in like.items())
    return tuple(sum(count * counted[name][key] for name, count in like.items()) / alone for key in ("refills", "writebacks"))


def count(traces, binary):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "simulate"))
    from event_memory import simulate
    found = {}
    for trace in json.load(gzip.open(traces)):
        if trace["probe"] == "7":
            row = simulate([dict(id="cpu", agent="cpu", events=trace["events"], in_cache_ps=trace["in_cache_ps"])], binary=binary)["cpu"]
            found[f"{trace['name']} {trace['a']}"] = dict(refills=row["d_refills"], writebacks=row["writebacks"])
    return found


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("out"); ask.add_argument("log"); ask.add_argument("forecasts", nargs="+"); ask.add_argument("--lines", nargs=2)
    args = ask.parse_args()
    out, log, forecasts = args.out, args.log, args.forecasts
    found = {"console": table(console(log)), **{Path(path).stem: table(forecast(path)) for path in forecasts}}
    counted = count(*args.lines) if args.lines else json.loads(Path(out).read_text())["lines"]
    Path(out).write_text(json.dumps(dict(added=found, lines=counted), indent=1) + "\n")
    for name, row in found["console"].items():
        print(f"{name:18}" + "".join(f"  {source} " + " ".join(f"{100 * pieces[name][load] / pieces[name]['alone']:5.1f}" for load in LOADS)
                                     for source, pieces in found.items() if name in pieces))
