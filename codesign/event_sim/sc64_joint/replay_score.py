"""Validate and reduce pin observations for variable-sized Image C workloads."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import shlex
import subprocess

from .traffic import plans

PI = "n cart bytes need seen before start first end min_fill wrong memory_bad missing_oe empty".split()
SD = "n cart sectors first rx ack commit head poll visible".split()
END = ("words wrong memory_bad first_bad missing_oe empty visits under_pi blocked full refresh "
       "stopped polls pi_done end sd_bad violations map_bad early badgroup").split()


def records(text, tag, fields):
    values = []
    for line in text.splitlines():
        if line.startswith(tag + ","):
            row = [int(k) for k in line.split(",")[1:]]
            values.append(dict(zip(fields, row, strict=True)))
    return values


def decode(plan, text):
    plan.check()
    if (text.splitlines().count("REPLAY_OK") != 1 or "FAIL" in text or "%Error" in text
            or "MODEL fifo overflow" in text):
        raise ValueError(f"failed or incomplete replay {plan.name}")
    reads, writes = records(text, "RPI", PI), records(text, "RSD", SD)
    end, = records(text, "REND", END)
    if any(end[k] for k in ("missing_oe", "empty", "sd_bad", "violations", "map_bad",
                            "early", "badgroup")):
        raise ValueError(f"{plan.name}: invalid pin or data observation")
    if (end["words"]*2 != sum(r.size for r in plan.reads)
            or end["visits"]*16 != sum(w.sectors*512 for w in plan.writes)):
        raise ValueError("transfer totals differ")
    if plan.negative:
        seam = (131072 - plan.reads[0].cart % 131072)//2
        if end["first_bad"] != seam or end["wrong"] != end["words"] - seam:
            raise ValueError("negative control did not expose the exact wrap")
    elif end["wrong"] or end["memory_bad"] or end["first_bad"] != -1:
        raise ValueError("PI mismatch")
    if end["wrong"] != end["memory_bad"]:
        raise ValueError("independent card and memory references disagree")
    for i, (w, x) in enumerate(zip(plan.writes, writes, strict=True)):
        prior = writes[i-1]["head"] if i else 0
        if ((x["n"], x["cart"], x["sectors"]) != (i, w.cart, w.sectors)
                or not prior <= x["first"] <= x["rx"] <= x["ack"] <= x["commit"] <= x["head"] <= x["visible"]
                or x["poll"] >= x["visible"] or x["visible"] > end["end"]):
            raise ValueError((plan.name, "incorrect SD order", i, x))
        x.update(ack_to_commit=x["commit"]-x["ack"], commit_to_head=x["head"]-x["commit"],
                 head_to_visible=x["visible"]-x["head"])
    for i, (r, x) in enumerate(zip(plan.reads, reads, strict=True)):
        if ((x["n"], x["cart"], x["bytes"], x["need"]) != (i, r.cart, r.size, r.need)
                or not r.need <= x["seen"] <= len(writes)
                or not x["before"] <= x["start"] < x["first"] < x["end"]
                or (r.need and x["start"] < writes[r.need-1]["visible"])
                or (i and x["before"] != reads[i-1]["end"])
                or x["empty"] or x["missing_oe"] or x["min_fill"] <= 0):
            raise ValueError((plan.name, "incorrect PI release", i, x))
        x.update(slot=r.slot, band=r.band, wait=x["start"]-x["before"],
                 service=x["end"]-x["start"], first_age=x["first"]-x["start"])
    if (sum(x["wrong"] for x in reads) != end["wrong"] or
            (reads and reads[-1]["end"] != end["pi_done"])):
        raise ValueError("per-request totals do not reconcile")
    return dict(pi=reads, sd=writes, end=end, negative=plan.negative)


def read(build, plan):
    log = build / (plan.name + ".log")
    text = log.read_text() if log.exists() else ""
    if "\x00" in text or "REPLAY_OK" not in text:
        text = subprocess.check_output(["fleet-ssh", "-C", str(build), "mac.local",
                                        "cat " + shlex.quote(log.name)], text=True)
    return decode(plan, text)


def distribution(values):
    x = list(values)
    return {"n": len(x), "min": min(x), "median": median(x), "max": max(x), "mean": mean(x)}


def describe(case):
    pi, sd, end = (case[k] for k in ("pi", "sd", "end"))
    out = {**end, "requests": len(pi), "jobs": len(sd),
           "sd_bytes": sum(x["sectors"]*512 for x in sd),
           "pi_ticks": sum(x["service"] for x in pi), "pi_wait": sum(x["wait"] for x in pi)}
    if pi and not case["negative"]:
        out.update(min_fill=min(p["min_fill"] for p in pi), first_word=distribution(
            p["first_age"] for p in pi), pi_active_MBps=200*end["words"]/out["pi_ticks"])
    if sd:
        out.update(first_head=sd[0]["head"], final_head=sd[-1]["head"],
                   first_visible=sd[0]["visible"], final_visible=sd[-1]["visible"],
                   sd_head_MBps=100*out["sd_bytes"]/sd[-1]["head"])
        for k in ("ack_to_commit", "commit_to_head", "head_to_visible"):
            out[k] = distribution(w[k] for w in sd)
    return out


def compare(cases):
    compact = {name: describe(c) for name, c in cases.items()}
    metrics = dict(positive_cases=len(cases)-1)
    positive = [r for r in cases.values() if not r["negative"]]
    for key in ("words", "wrong", "missing_oe", "empty", "sd_bad", "violations",
                "map_bad", "early", "badgroup"):
        metrics[key] = sum(c["end"][key] for c in positive)
    metrics["negative_wrong"] = compact["unsplit125"]["wrong"]
    metrics["negative_first"] = compact["unsplit125"]["first_bad"]
    pieces, deltas = {}, []
    for layout, count in (("aligned62", 131), ("stable213", 282)):
        resident = cases[f"resident_{layout}_0_{count}"]["pi"]
        fill = [p for n, c in cases.items() if n.startswith("fill_" + layout)
                and n != "fill_stable213_125_126" for p in c["pi"]]
        if (sorted((p["cart"], p["bytes"]) for p in resident) !=
                sorted((p["cart"], p["bytes"]) for p in fill)):
            raise ValueError("filled and resident coverage differ")
        bins = {}
        for p in resident:
            bins.setdefault(p["slot"], []).append(p)
        if len(bins) != count or any(sum(p["bytes"] for p in v) != 56832 for v in bins.values()):
            raise ValueError("missing full prefix")
        cuts = Counter(len(v) for v in bins.values())
        by_count = {n: distribution(sum(p["service"] for p in v) for v in bins.values()
                                    if len(v) == n) for n in cuts}
        pieces[layout] = {"slots": count, "requests": len(resident), "commands": dict(cuts),
                          "durations": by_count,
                          "split_band": dict(Counter(v[1]["band"] for v in bins.values() if len(v) == 3)),
                          "short": [p for p in resident if p["bytes"] <= 1024]}
        metrics[layout+"_requests"] = len(resident)
        metrics[layout+"_splits"] = cuts[3]
        for n in by_count:
            metrics[f"{layout}_{n}_ticks_median"] = by_count[n]["median"]
        for p in pieces[layout]["short"]:
            metrics[f"short_{p['bytes']}_ticks"] = p["service"]
    for kind in ("q4", "q6"):
        for phase, pause, slots in ((0, 1000, (70, 83, 125)), (0, 0, (125,)), (373, 0, (125,))):
            def name(slot):
                return f"{kind}_s{slot}_p{phase}_w{pause}_s0"
            ref = compact[name(69)]
            for slot in slots:
                row = compact[name(slot)]
                deltas.append(dict(kind=kind, slot=slot, phase=phase, pause=pause,
                                   **{k: row[k] - ref[k] for k in ("pi_ticks", "pi_wait", "first_head",
                                      "first_visible", "final_head", "final_visible", "pi_done", "blocked")}))
        hot, cold, serial = (compact[f"{kind}_{key}_p0_w1000_s{s}"]
                             for key, s in (("s125", 0), ("cold", 0), ("s125", 1)))
        metrics[kind+"_cold_minus_hot_ticks"] = cold["pi_done"] - hot["pi_done"]
        metrics[kind+"_serial_minus_overlap_ticks"] = serial["pi_done"] - hot["pi_done"]
        metrics[kind+"_hot_pi_done"] = hot["pi_done"]
    delays = {k: distribution(w[k] for r in positive for w in r["sd"])
              for k in ("ack_to_commit", "commit_to_head", "head_to_visible")}
    for k in delays:
        metrics[k+"_max"] = delays[k]["max"]
    for key in ("first_head", "final_head", "pi_done", "pi_ticks", "pi_wait"):
        metrics["seam_"+key+"_min"] = min(x[key] for x in deltas)
        metrics["seam_"+key+"_max"] = max(x[key] for x in deltas)
    for n in ("joint64", "joint16", "legacy2448", "fill_stable213_125_126"):
        metrics.update({n + "_" + k: v for k, v in compact[n].items() if isinstance(v, (int, float))})
    return dict(metrics=metrics, layouts=pieces, matched=deltas, tails=delays, cases=compact)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparison", type=Path)
    cli.add_argument("build", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--only", nargs="+")
    args = cli.parse_args()
    study = plans(json.loads(args.comparison.read_text()))
    observations = {n: read(args.build, study[n]) for n in args.only or study}
    results = ({n: describe(c) for n, c in observations.items()} if args.only else compare(observations))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("events", observations), ("summary", results)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(data, f, separators=(",", ":"))
            f.write("\n")
