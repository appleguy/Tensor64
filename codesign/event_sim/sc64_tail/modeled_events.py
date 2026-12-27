"""Recover the .300 modeled band calendar from accepted Image C guest traces.

The archive retains PI, status, publication and total guest time. Restore
consumer and gate spans from the exact guest.svh anchors and the original
rounded host profile. No observed HEAD or PI stamp enters the model.
"""
import argparse
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean

from ..band_events import compare, costs, validate
from .analyze_guest import C, check, fence, shape
from .physical_events import physical
from .profile_guest import profile
from .resident_score import compute_profile, groups

CART = 0x02000000


def modeled(run, name, host):
    """Decode a four-window CDEF guest. Times are relative to GW_PLAN origin."""
    summary = run["summary"]
    wall = summary["total_count"]
    spans = list(profile(host, "tile"))
    check(len(spans) == 112 and run["look"] and run["plan"]["jobs"] == 40,
          "expected the four-window lookahead run")
    ends = list(accumulate(512*n for n in shape(run["plan"]["partition"])))
    fragments = [[] for _ in spans]
    for t in run["transfers"]:
        seq = fragments[t["index"]]
        seq.append(dict(part=len(seq), cart=CART+t["offset"], size=t["bytes"],
                        start=t["start"], end=t["end"], launch=None, join=None,
                        carried=t["nested"]))
    polls = run["polls"]
    by_start = {p["lo"]:p for p in polls}
    launches = set(run["launch_ids"])
    bands = []
    for i, compute, prep in spans:
        pi = fragments[i]
        finish = pi[-1]["end"]
        # gw_transfer of the next prefix begins exactly at consume_start.
        # Without a prefix, the kind-2 post-consume read starts at deadline.
        # With no outstanding jobs gw_poll is a no-op.
        if i+1 in launches:
            start = fragments[i+1][0]["start"]
        elif i+1 == len(spans):
            start = wall-compute*C
        elif not pi[-1]["carried"]:
            poll = by_start.get(finish)
            start = poll["hi"] if poll and poll["kind"] == 1 else finish
        else:
            post = next((p for p in polls if p["lo"] >= finish and p["kind"] == 2), None)
            check(post is not None, "no timing anchor for carried band")
            start = post["lo"]-compute*C
        deadline = start+compute*C
        stop = max(deadline, fragments[i+1][0]["end"]) if i+1 in launches else deadline
        post = by_start.get(stop)
        if post:
            check(post["kind"] == (3 if i+1 in launches else 2), "wrong post-consumer read")
        gate_start = post["hi"] if post else stop
        gate = [gate_start, gate_start+prep*C] if prep else None

        # The decision concerns the incoming fragment. At a split this must
        # follow the prior band's LAST transfer. Never look ahead to a retry.
        read = None
        if i % 28:
            previous = bands[-1]
            end = previous["pi"][-1]["end"]
            read = next((p for p in polls if end <= p["lo"]
                         and p["hi"] <= previous["consume"][0] and p["kind"] in (1, 3)), None)
        required = fence(i, ends)
        raw = run["jobs"][required-1]["raw_close"]
        check(run["jobs"][required-1]["observed"] <= pi[0]["start"], "unobserved release")
        bands.append(dict(band=i, source="cdef"[i//28], slot=i%2, pi=pi,
                          consume=[start, deadline], gate=gate, carry=i in launches,
                          head_required=required, head_seen=read["new"] if read else None,
                          head_read=[read["lo"], read["hi"]] if read else None,
                          raw=[raw, raw]))
    case = validate(dict(case=name, evidence="modeled", clock_hz=46875000,
                         origin_count=None, wall=wall, bands=bands, poll_spans=polls,
                         publications=run["publications"], trace=dict(case=name, plan=run["plan"])))
    actual = costs(case)
    for field in ("consumer", "gate", "exposed_pi"):
        check(actual[field] == summary[field+"_count"], f"wrong {field} occupancy")
    return case


def study(diagnostic, observed, control):
    check(observed["trace_usable"] and observed["timing_usable"]
          and [c["case"] for c in observed["cases"]] == ["k144_0","k160_1","k160_2","k144_3"],
          "expected the accepted distinct CDEF pair")
    earlier = compute_profile(groups(control)["tile"])
    traces, pairs, metrics = {}, {}, {}
    for key, runs in diagnostic["runs"].items():
        measured = [c for c in observed["cases"] if c["arm"] == key]
        current = compute_profile(measured)
        for c in measured:
            event = validate(physical(c))
            price = costs(event)
            for term in ("consumer", "gate", "exposed_pi"):
                check(price[term] == c[term+"_count"], "different physical accounting")
            check(price["other"] == c["unmarked_count"], "different unmarked time")
            traces[c["case"]] = event
        for mode, run in runs.items():
            name = key+"_"+mode
            host = current if mode in ("host","both") else earlier
            predicted = traces[name] = modeled(run, name, host)
            scores = pairs[name] = [compare(predicted, traces[c["case"]]) for c in measured]
            for term in scores[0]["delta"]:
                metrics[name+"_"+term] = mean(s["delta"][term] for s in scores)
            metrics[name+"_changed"] = sum(len(s["changed"]) for s in scores)
    return dict(traces=traces, pairs=pairs, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Image C evidence root")
    args = parser.parse_args()
    data = study(*(json.loads((args.evidence/folder/"comparison.json").read_text())
                   for folder in ("rtl-distinct-timing-diagnostics", "chain-distinct-measured",
                                  "chain-resident-measured")))
    print(json.dumps(data))


if __name__ == "__main__":
    main()
