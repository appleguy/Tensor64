"""Locate missed PI prefixes against raw DAT/DMA closure in a verified Q8 chain.

Usage: python3 -B scripts/q8_sd_frontier.py comparison.json
The reported overlap is a local ceiling under fixed observed CPU brackets and
fixed synchronous PI durations. It excludes poll, control and visibility cost.
"""
import argparse
from bisect import bisect_left, bisect_right
from itertools import accumulate
import json
from statistics import mean

from q8_capture_log import q8_sd_duo as duo, q8_sd_log as sd


def positions(case):
    """Intersect each missed band's gate with its preceding consumer."""
    jobs = case["trace"]["jobs"]
    edges = tuple(accumulate(sd.SIZES))
    polls = case["poll_spans"]
    highs = [p["hi"] for p in polls]
    first = {p["index"]: p for p in case["transfers"] if p["part"] == 0}
    cpu = case["consumer_spans"]
    if (len(cpu) != 4*duo.BANDS or len(jobs) != 4*duo.JOBS or
            case["trace"]["problems"] or sorted(first) != list(range(len(cpu)))):
        raise ValueError("need a complete four-expert trace")
    rows = []
    for i, c in enumerate(cpu[:-1]):
        target = i+1
        expert, band = divmod(target, duo.BANDS)
        if band == 0:  # the guest never crosses a bundle boundary
            continue
        gate = expert*duo.JOBS + bisect_left(duo.ENDS, edges[band])+1
        pi = first[target]
        # This is the last observed value on entry. The original paired
        # schedules have no poll nested within a CPU consumer.
        before = bisect_right(highs, c["start"])-1
        if before < 0 or (before+1 < len(polls) and polls[before+1]["lo"] < c["end"]):
            raise ValueError("missing decision poll or nested observer")
        state = polls[before]
        if state["head"] >= gate:
            if pi.get("nested_band") != i:
                raise ValueError("eligible prefix was not carried")
            continue
        if "nested_band" in pi or pi["start"] < c["end"]:
            raise ValueError("unreleased prefix")
        lo, hi = jobs[gate-1]["endpoint_count"]
        published = case["published_ticks"][gate-1] <= c["start"]
        # One Count of uncertainty in each CPU read. A DMA fall does
        # not prove that list status is already visible to a bus read.
        service = pi["end"]-pi["start"]
        upper = min(service, c["end"]+1-max(lo, c["start"])) if published else 0
        rows.append(dict(incoming=target, local=band, expert=expert, head=state["head"],
                         required=gate, published=published, poll_reason=state["reason"],
                         poll_minus_raw=[state["lo"]-hi, state["hi"]+1-lo],
                         raw_from_start=[lo-c["start"]-1, hi-c["start"]],
                         first_success_from_start=case["observed_ticks"][gate-1]-c["start"],
                         span=c["count"], tiles=c["calls"], prefix_bytes=pi["bytes"],
                         synchronous_count=service, local_ceiling=max(0, upper)))
    return rows


def analyze(data):
    if not (data["timing_usable"] and data["trace_usable"] and data["mode"] == "image_c"):
        raise ValueError("physical timing and complete traces required")
    by_case = {c["case"]: positions(c) for c in data["cases"] if c["watch"]["on"]}
    metrics, arms = {}, {}
    for arm in sorted({c["arm"] for c in data["cases"]}):
        cases = [by_case[c["case"]] for c in data["cases"] if c["arm"] == arm and c["watch"]["on"]]
        if len(cases) != 2:
            raise ValueError("need two recorded comparisons per schedule")
        candidates = []
        for target in range(4*duo.BANDS):
            seen = [r for rows in cases for r in rows if r["incoming"] == target]
            if len(seen) != 2 or min(r["local_ceiling"] for r in seen) <= 0:
                continue
            candidates.append(dict(incoming=target, required=seen[0]["required"],
                                   min_ceiling=min(r["local_ceiling"] for r in seen),
                                   max_raw_from_start=max(r["raw_from_start"][1] for r in seen),
                                   min_span=min(r["span"] for r in seen)))
        arms[arm] = sorted(candidates, key=lambda r: (-r["min_ceiling"], r["incoming"]))
        metrics[arm+"_misses"] = mean(map(len, cases))
        metrics[arm+"_repeat_candidates"] = len(candidates)
        metrics[arm+"_best_local_ceiling"] = max((r["min_ceiling"] for r in candidates), default=0)
    return dict(metrics=metrics, repeated=arms, misses=by_case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=argparse.FileType("r"))
    args = parser.parse_args()
    print(json.dumps(analyze(json.load(args.comparison)), indent=2))
