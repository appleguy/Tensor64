"""Disentangle a delayed first status read from SD arbitration and expert polling.

The PI master is open-loop. Hold the initial list back until projection joins
to compare FIFO depth and stroke timing against an identical PI load. For
the demand window, partition the observed action calendar exactly once.
All times are in 100 MHz ticks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from .ledger import check, run_layer, stem
from .ledger_score import ERRORS, load
from .prefetch import select


def deferred(layer, first_issue):
    """Run the projection schedule first. Restore the same post-to-poll budget."""
    n = sum(p[4] == 4 for p in layer.fragments)
    post, *body = layer.actions[:1+n]
    gate = layer.actions[1+n]
    check(layer.early and n and post[:3] == (0, 0, 0) and post[5] == layer.early and
          all(f[4] == 4 for f in layer.fragments[:n]) and
          all(a[:2] == (3, i) and not a[4] for i, a in enumerate(body)) and
          gate[0] == 2 and gate[4] == layer.early and first_issue >= post[3],
          "invalid projection prelude")
    body[0] = (*body[0][:2], first_issue, *body[0][3:])
    ref = layer.reference
    wait = ref[n+1][0]-ref[0][1]
    check(wait >= gate[2], "inconsistent first poll budget")
    gate = (*gate[:2], wait, *gate[3:6], wait, *gate[7:])
    start = ref[n][1]
    actions = (*body, post, gate, *layer.actions[n+2:])
    reference = (*ref[1:n+1], (start, start+post[3]),
                 *((a+start, b+start) for a, b in ref[n+1:]))
    return replace(layer, actions=actions, reference=reference)


def projection(data):
    return [p for p in data["pi"] if p["rank"] == 4]


def contrast(a, b):
    """Only compare the resident reads. The delayed SD list is not a speed trial."""
    live, held = projection(a), projection(b)
    check(live and a["start"] == b["start"] and
          a["posts"][0]["end"] <= live[0]["issue"] == held[0]["issue"] and
          b["posts"][0]["start"] >= held[-1]["joined"] and
          b["sd"][0]["rx_first"] > held[-1]["joined"] and
          a["sd"][0]["rx_first"] < live[-1]["joined"] and
          a["sd"][0]["head"] > live[0]["issue"], "invalid SD separation")
    for x,y in zip(live, held, strict=True):
        check(all(x[k] == y[k] for k in ("index", "cart", "size", "source", "need", "prefix"))
              and x["ack"] == y["ack"] == x["seen"] == y["seen"] == 0,
              "different resident transfers")
    result = dict(reads=len(live), body_bytes=sum(p["size"] for p in live),
                  live_floor=min(p["minimum"] for p in live),
                  held_floor=min(p["minimum"] for p in held),
                  lower_floor=sum(x["minimum"] < y["minimum"] for x,y in zip(live,held)),
                  higher_floor=sum(x["minimum"] > y["minimum"] for x,y in zip(live,held)),
                  live_slip=live[-1]["join_delta"], held_slip=held[-1]["join_delta"],
                  final_shift=live[-1]["joined"] - held[-1]["joined"],
                  live_poll=a["reads"][0]["start"], held_post=b["posts"][0]["start"])
    for k in ("issue", "launch", "first", "end", "joined"):
        result["max_"+k] = max(abs(x[k]-y[k]) for x,y in zip(live,held))
    return result


def demand(data, layer):
    """Measure disjoint intervals. Keep the mandatory pre-idle gap outside waiting."""
    first, last = data["posts"][1], data["pi"][-1]
    lo, hi = first["action"], last["action"]
    def inside(seq):
        return [e for e in data[seq] if lo <= e["action"] <= hi]
    pi, posts, groups, reads = map(inside, ("pi", "posts", "idle", "reads"))
    check(all(p["rank"] != 4 for p in pi) and len(posts) == 7 and
          len(pi)+len(posts)+len(groups)+sum(r["kind"] == 1 for r in reads) == hi-lo+1,
          "uncovered demand action")
    wire = sum(p["end"]-p["launch"] for p in pi)
    # A kind 4 read follows a whole inter-poll gap, even when the first
    # status check falls on an otherwise ready PI or publication action.
    intervals = dict(
        wire=wire,
        outside_wire=sum(p["joined"]-p["issue"] for p in pi)-wire,
        post=sum(p["end"]-p["start"] for p in posts),
        sample=sum(r["end"]-r["start"] for r in reads if r["kind"] == 1),
        wait=sum(g["end"]-g["start"]-g["required"] for g in groups),
        catchup=sum(r["end"]-r["start"]+layer.period[1] for r in reads if r["kind"] == 4),
        other=sum(a[6] if a[0] == 2 else a[2] for a in layer.actions[lo+1:hi+1]))
    duration = last["joined"]-first["start"]
    check(min(intervals.values()) >= 0 and sum(intervals.values()) == duration,
          f"unaccounted demand time {duration-sum(intervals.values())}")
    return dict(**intervals, total=duration, requests=len(pi),
                explicit_reads=sum(r["kind"]==1 for r in reads),
                idle_reads=sum(r["kind"]==2 for r in reads),
                catchup_reads=sum(r["kind"]==4 for r in reads))


def paired(data, studies):
    metrics = {}
    comparisons = {}
    for tag, (layer, _) in studies.items():
        if not tag.startswith("aligned-fused_"):
            continue
        base = tag.replace("aligned-fused_", "wide4_")
        row = comparisons[tag] = {}
        for k in (tag, base):
            entry = studies[k][0]
            name = stem(f"prefetch_{k}_mixed", entry, "off")
            row[k] = demand(data[name], entry)
        row["delta"] = {k:v-row[base][k] for k,v in row[tag].items()}
        for k, v in row["delta"].items():
            metrics["delta_"+k] = metrics.get("delta_"+k, 0)+v
    check(bool(comparisons), "no matched demand")
    return metrics, comparisons


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "build", "observed", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cases", nargs="+", default=["fixed_00", "wide4_01", "wide4_10",
                                                   "aligned-fused_04", "aligned-fused_07",
                                                   "aligned-fused_11"])
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    build = args.build.resolve()
    studies = select(args.root.resolve(), range(12), aligned=True)
    original = json.loads(args.observed.read_text())["observed"]
    metrics, comparisons = paired(original, studies)
    cases = {}
    for tag in args.cases:
        layer = studies[tag][0]
        mixed = (build, f"prefetch_{tag}_mixed", layer, "off")
        data = original[stem(mixed[1], layer, "off")]
        check(data == load(*mixed), "source replay differs")
        stimulus = deferred(layer, data["pi"][0]["issue"])
        cases[tag] = data, (build, "deferred_"+tag, stimulus, "off")
    if args.run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda pair: run_layer(*pair[1]), cases.values()))
        check(all(done), "incomplete deferred replay")
        return
    raw, results = {}, {}
    for tag, (mixed, params) in cases.items():
        raw[tag] = load(*params)
        results[tag] = contrast(mixed, raw[tag])
    metrics.update(controls=len(results), recuts=len(comparisons))
    for k in ("reads","body_bytes","lower_floor","higher_floor","live_slip","held_slip","final_shift"):
        metrics[k] = sum(c[k] for c in results.values())
    for k in ("issue", "launch", "first", "end", "joined"):
        metrics["max_"+k] = max(c["max_"+k] for c in results.values())
    for k in ("live_floor", "held_floor"):
        metrics[k] = min(c[k] for c in results.values())
    for k in ERRORS+["words","visits","jobs","requests","wrap"]:
        metrics[k] = sum(d["end"][k] for d in raw.values())
    summary = dict(metrics=metrics, controls=results, demand=comparisons)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
