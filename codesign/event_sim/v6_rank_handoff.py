"""Price equal early SD work with different two-page consumption patterns.

The prefix menu controls *use*, not speculation. All five patterns start
from the same eight completed transfers. Only the first two selected ranks
may read landed pages in the synthetic ABAB fixture.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from .v6_handoff import demand, OFFSETS
from .v6_handoff_score import compare, projected, TICKS_PER_MS
from .v6_schedule import profiles

SLOTS = dict(discard=(), stack=(0,2), split=(0,1), late=(1,3), hit=(0,1,2,3))
ORDER = tuple(SLOTS) + tuple(reversed(SLOTS))
CONTRASTS = dict(first=("discard","split"), second=("split","hit"),
                 stack=("split","stack"), late=("split","late"),
                 all=("discard","hit"))
SCRATCH = 0x02D20000


def read(path):
    return json.loads(path.read_bytes())


def selected(pages, slots):
    result = [dict(p, hit=p["slot"] in slots) for p in pages]
    if tuple(p["label"] for p in result) != tuple("A0 B0 A1 B1 C1 D0 D1 F0".split()):
        raise ValueError("expected fixed handoff slate")
    if any(p["hit"] and not p["slot"] in (0,1,2,3) for p in result):
        raise ValueError("invalid use of a wrong prediction")
    return result


def predict(root):
    previous = read(root/"v6-list-handoff-20261227/trace.json")
    pages = previous["pages"]
    lba = pages[0]["lba"] - OFFSETS["A"]
    saved = profiles(*(read(root/f"chain-resident{suffix}-measured/comparison.json")
                       for suffix in ("-watch","")))
    result = {}
    for service in saved:
        anchor = previous["profiles"][service.name]["arms"]
        fixed = anchor["miss"]["fixture"] - anchor["miss"]["count"]["wall"]
        arms = {}
        for label, slots in SLOTS.items():
            run = demand(service, selected(pages,slots), 8, 2, lba, scratch=SCRATCH)
            run["fixture"] = fixed + run["count"]["wall"]
            ctrl = {"discard":"miss", "hit":"hit", "stack":"a_only"}.get(label)
            if ctrl and projected(run) != projected(anchor[ctrl]):
                raise ValueError("changed original control timing")
            arms[label] = run
        result[service.name] = arms
    return dict(pages=pages, slots=SLOTS, profiles=result, scratch=SCRATCH,
                source="Matched .14 fixed-calendar eight-post control, original service profiles.",
                units="Count from demand start except fixture includes preceding fixed PI interval.")


def comparison(forecast, measured=None):
    fields = ("combined","early","wall","carries","last_head","pi_exposed","b_post","first_ready","b_ready")
    if measured is not None:
        cases = measured["cases"]
        if (measured["mode"] != "image_c" or not measured["timing_usable"] or
                [c["case"] for c in cases] != [f"{label}{i}" for i,label in enumerate(ORDER)] or
                any(c["buffers"]["addresses"] != cases[0]["buffers"]["addresses"] for c in cases)):
            raise ValueError("need all ten arms with unchanged target addresses")
    details, pairs = {}, []
    for j, name in enumerate(("resident1","resident6")):
        arms = forecast["profiles"][name]
        row = {}
        for i, (label, slots) in enumerate(SLOTS.items()):
            if measured is None:
                row[label] = {"forecast": projected(arms[label])}
            else:
                case = cases[9-i if j else i]
                row[label] = compare(case, arms[label], slots=slots)
        details[name] = row
        for field in (("forecast",) if measured is None else ("forecast","observed","error")):
            deltas = {}
            for label,(a,b) in CONTRASTS.items():
                d = {k:row[a][field][k]-row[b][field][k] for k in fields}
                deltas[label] = dict(d,ms=d["combined"]/TICKS_PER_MS)
            pairs.append(dict(profile=name, field=field, deltas=deltas))
    metrics = {}
    for field in ("forecast","observed","error"):
        group = [r for r in pairs if r["field"] == field]
        if not group:
            continue
        for label in CONTRASTS:
            metrics[f"{field}_{label}_ms"] = mean(r["deltas"][label]["ms"] for r in group)
        for label in SLOTS:
            for k in ("combined", "carries", "early"):
                metrics[f"{field}_{label}_{k}"] = mean(r[label][field][k] for r in details.values())
    return dict(pairs=pairs, details=details, metrics=metrics, contrasts=CONTRASTS,
                scope="Positive = first arm slower. Synthetic components on an identical eight-page slate. "
                      "Two mirrors, elapsed includes early PI. No score for predicting the slate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predict", type=Path, help="Image C evidence root")
    group.add_argument("--capture", type=Path, help="verified result")
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if args.predict:
        forecast = predict(args.predict)
        args.forecast.write_text(json.dumps(forecast, separators=(",",":"))+"\n")
        report = comparison(forecast)
    else:
        report = comparison(read(args.forecast),read(args.capture))
    if args.metrics:
        args.metrics.write_text(json.dumps(report["metrics"],indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
