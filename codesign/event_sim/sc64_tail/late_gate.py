"""Measure how a late gate changes legal launches in the existing Image C chip.

The previous A/B observation supplies the independent K-dependent shift.
Other points are symmetric timing sensitivities. No transfer is forced.
"""
from statistics import mean


SHIFTS = {"minus4000": -4000, "minus1000": -1000, "plus1000": 1000, "plus4000": 4000}


def offsets(source):
    def last_cost(k):
        cases = source[k]["cases"]
        if not all([r["after"] for r in c["gate_spans"]] == [15, 43, 71, 99] for c in cases):
            raise ValueError("expected four ordered activation spans")
        return mean(c["gate_spans"][-1]["count"] for c in cases)

    delta = last_cost(160) - last_cost(144)
    return {**{name: {144: value, 160: value} for name, value in SHIFTS.items()},
            "abshift": {144: -delta, 160: delta}}


def with_shift(source, delta):
    cases = []
    for case in source["cases"]:
        spans = case["gate_spans"]
        if [s["after"] for s in spans] != [15, 43, 71, 99] or spans[-1]["count"] + delta <= 0:
            raise ValueError("invalid last gate")
        updated = dict(spans[-1], count=spans[-1]["count"] + delta)
        cases.append(dict(case, gate_spans=spans[:-1] + [updated]))
    return dict(source, cases=cases)


def sweep(base, opposite):
    return {name: {k: with_shift(opposite[k], delta) for k, delta in pair.items()}
            for name, pair in offsets(base).items()}


def responses(runs, baseline, base):
    result = {}
    for name, pair in offsets(base).items():
        for k, delta in pair.items():
            key = f"k{k}"
            current = runs[name][key]
            center = baseline[key]
            summary = current["summary"]
            changes = {f: summary[f] - center["summary"][f] for f in
                       ("total_count", "d_last_head", "tail_count", "gate_count", "consumer_count",
                        "raw_end", "exposed_pi_count", "other_count", "polls")}
            # Raw service completes after this gate. The programmed card table
            # stays fixed, but arbitration can change the observed inter-job gap.
            if (abs(changes["gate_count"] - delta) > 0.5 or changes["consumer_count"] != 0
                    or current["publications"] != center["publications"]):
                raise ValueError("unexpected change upstream of the last gate")
            gap_delta = current["jobs"][-1]["gap_ns"] - center["jobs"][-1]["gap_ns"]
            old, new = (set(r["launch_ids"]) for r in (center, current))
            result[f"{name}_{key}"] = dict(delta=delta, changes=changes, added=sorted(new-old),
                                          removed=sorted(old-new), final_gap_change_ns=gap_delta,
                                          feedback=changes["total_count"]-changes["gate_count"])
    return result
