"""Locate the first changed carry decisions on a frozen ABAB handoff.

All clocks are demand-relative Count. Observed HEAD constrains visibility,
never raw DAT. Re-anchoring media on observed TAILs is a conditional test,
not a free-running simulation or a new fit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from .band_events import costs, pi_interval, validate
from .sc64_tail.physical_events import physical
from .v6_handoff import RANKS, SCRATCH
from .v6_prefix_score import BREAKDOWN, difference
from .v6_schedule import BANDS, IDLE_COUNT, PAGE, profiles, replay


def frozen(service, arm, pages, hit, *, scratch=SCRATCH):
    """Recover omitted unsuccessful polls from the original schedule."""
    sources = []
    for rank, label in enumerate(RANKS):
        hot = tuple(p["cart"] for p in pages if p["hit"] and p["label"][0] == label)
        sources.append((len(hot)*PAGE, hot) if hot and hit and rank < 2 else (0,0))
    run = replay(service, sources, scratch, detail=True)
    if run["count"] != arm["count"] or run["launches"] != arm["launches"]:
        raise ValueError("different frozen schedule")
    return run["events"]


def endpoints(service, descriptors, posts):
    """Visible = max(TAIL, previous raw + gap) + DAT + visibility.

    Keep the max-plus terms for an exact local sensitivity to a common
    multiplier on DAT alone. A new publication can hide earlier service.
    """
    tails = {p["first"]:p["end"] for p in posts}
    first = {}
    terms = []
    out = {}
    for d in descriptors:
        rank, job = d["rank"], d["job"]
        k = rank*10 + job - first.setdefault(rank,job)
        dat, gap = service.dat[k], service.gaps[k]
        if dat != d["end"]-d["start"]:
            raise ValueError("changed descriptor service")
        terms = [(t+gap, n+dat) for t,n in terms]
        if job in tails:
            terms.append((tails[job],dat))
        out[job+1] = [(t+service.visibility,n) for t,n in terms]
    return out


def visibility(terms):
    return max(t+n for t,n in terms)


def threshold(terms, at):
    """Largest relative DAT change (%) allowing visibility by this instant."""
    return 100*(min((at-t)/n for t,n in terms)-1)


def head_bracket(polls, required):
    """Unknown sample offsets within reads. Bound by last old and first new."""
    first = next(i for i,p in enumerate(polls) if p["head"] >= required)
    return [polls[first-1]["lo"] if first else 0, polls[first]["hi"]]


def window(polls, cut, initial):
    last = next((p for p in reversed(polls) if p["hi"] <= cut), None)
    return last or dict(lo=0,hi=0,head=initial,reason="initial")


def segments(ledger, limit):
    """Disjoint wall buckets through limit. No second bill for nested PI."""
    totals = Counter()
    end = 0
    for lo,hi,kind in ledger:
        if lo >= limit:
            break
        if lo < end or hi < lo:
            raise ValueError("overlap in exclusive ledger")
        totals[kind] += min(hi,limit)-lo
        end = hi
    totals["outside"] = limit-sum(totals.values())
    return {k:totals[k] for k in BREAKDOWN}


def charge(ledger, band, carried, lo, hi, consume):
    """Add exposed intervals only and return exposed PI ticks."""
    if not carried:
        ledger.append((lo,hi,"pi_exposed"))
        return hi-lo
    start,end = consume[band-1]
    if not lo <= start <= end <= hi:
        raise ValueError("carry does not enclose previous consumer")
    ledger.extend(((lo,start,"pi_exposed"),(end,hi,"pi_exposed")))
    return hi-lo-(end-start)


def ledgers(case, arm, service, events):
    # The generic .300 adapter's local fence has no early jobs. Here use
    # the actual whole-band global fence from the matching .14.2 arm.
    obs = physical(case)
    needed = {row["band"]:row["required"] for row in arm["pi"]}
    for b in obs["bands"]:
        b["head_required"] = needed[b["band"]]
    if costs(validate(obs))["exposed_pi"] != case["exposed_pi_count"]:
        raise ValueError("inconsistent PI envelope")
    offset = case["early_jobs"]
    actual = [(p["lo"],p["hi"],"poll") for p in case["poll_spans"]]
    actual.extend((p["start"],p["end"],"post") for p in case["publications"])
    ac = [b["consume"] for b in obs["bands"]]
    mc = [(e["start"],e["end"]) for e in events if e["kind"]=="consume"]
    model, mpolls, modeled_pi = [], [], []
    for e in events:
        kind = e["kind"]
        if kind == "pi":
            modeled_pi.append(e)
        elif kind == "head":
            mpolls.append(dict(lo=e["start"],hi=e["end"],head=e["after"]+offset,reason="model"))
            model.append((e["start"],e["end"],"poll"))
        elif kind in ("gate","post","consume"):
            model.append((e["start"],e["end"],kind))
    observed_pi = []
    for b in obs["bands"]:
        observed_pi.extend(b["pi"])
        actual.append((*b["consume"],"consume"))
        if b["gate"]:
            actual.append((*b["gate"],"gate"))
    rows = {}
    residual, envelopes = Counter(), Counter()
    for a,m,d in zip(observed_pi,modeled_pi,arm["pi"],strict=True):
        i = d["band"]
        if (m["band"],m["required"]+offset,m["start"],m["end"],m["carried"]) != (
                i,d["required"],d["start"],d["end"],d["carried"]):
            raise ValueError("changed forecast PI")
        lo,hi = pi_interval(a)
        amt = charge(actual,i,a["carried"],lo,hi,ac)
        start,stop = m["start"],m["end"]
        if m["carried"]:
            start -= service.launch
            stop = max(stop,mc[i-1][1])+service.join
        ref = charge(model,i,m["carried"],start,stop,mc)
        group = ("new" if a["carried"] else "lost") if a["carried"]!=m["carried"] else (
            "retained" if a["carried"] else "synchronous")
        residual[group] += amt-ref
        if group == "retained":
            # Compare only the same carries. Launch and join brackets
            # exclude the guest's work between the stamps and consumption.
            before,after = ac[i-1]
            envelopes["launch"] += a["launch"][1]-lo-service.launch
            envelopes["before_consume"] += before-a["launch"][1]
            envelopes["before_join"] += a["join"][0]-after
            envelopes["join"] += hi-a["join"][0]-service.join
            envelopes["overrun"] -= max(0,m["end"]-mc[i-1][1])
        if not a["part"] and i%BANDS:
            rows[i] = dict(required=needed[i], modeled=m["carried"], observed=a["carried"],
                           forecast_cut=start if m["carried"] else mc[i-1][0],
                           actual_cut=lo if a["carried"] else ac[i-1][0],
                           prior_join=obs["bands"][i-1]["pi"][-1]["end"],
                           exposed=[ref,amt])
    if sum(envelopes.values()) != residual["retained"]:
        raise ValueError("inconsistent retained carry times")
    return sorted(model), sorted(actual), mpolls, rows, dict(residual), dict(envelopes)

def diagnose(case, arm, score, service, pages, *, scratch=SCRATCH):
    events = frozen(service, arm, pages, bool(case["routed_bytes"]), scratch=scratch)
    model, actual, mpolls, rows, residual, envelopes = ledgers(case, arm, service, events)
    polls, initial = case["poll_spans"], case["early_jobs"]
    for ledger,key in ((model,"forecast"),(actual,"observed")):
        target = score[key]
        if segments(ledger,target["wall"]) != {k:target[k] for k in BREAKDOWN}:
            raise ValueError("nonclosing wall partition")
    if sum(residual.values()) != score["error"]["pi_exposed"]:
        raise ValueError("nonclosing PI residual")
    service_at = endpoints(service,arm["descriptors"],case["publications"])
    control = endpoints(service,arm["descriptors"],arm["posts"])
    releases = {}
    for d in arm["descriptors"]:
        required = d["job"]+1
        if visibility(control[required]) != d["visible"]:
            raise ValueError("different frozen visible time")
        lo,hi = head_bracket(polls,required)
        terms = service_at[required]
        at = visibility(terms)
        releases[required] = dict(frozen_visible=d["visible"],tail_adjusted=at,
                                  visibility_interval=[lo,hi],error_interval=[lo-at,hi-at],
                                  dat_percent=[threshold(terms,t) for t in (lo,hi)])
    # Are all observed release brackets compatible with a single DAT
    # multiplier, holding visibility and gaps fixed at their original values?
    limits = [max(r["dat_percent"][0] for r in releases.values()),
              min(r["dat_percent"][1] for r in releases.values())]
    changed = []
    match = Counter()
    for i,row in rows.items():
        required = row["required"]
        p = window(mpolls,row["forecast_cut"],initial)
        q = window(polls,row["actual_cut"],initial)
        if ((p["head"]>=required) != row["modeled"] or (q["head"]>=required) != row["observed"]):
            raise ValueError(f"carry not explained by observed fence at {i}")
        row.update(modeled_poll=p, actual_poll=q, retained_head=q["hi"] < row["prior_join"])
        if required > initial:
            r = releases[required]
            at = r["tail_adjusted"]
            row.update(model_slack=(p["lo"]+p["hi"])//2-r["frozen_visible"],
                       poll_only_slack=[q[t]-r["frozen_visible"] for t in ("lo","hi")],
                       calendar_slack=[q[t]-at for t in ("lo","hi")],
                       dat_ceiling_percent=[threshold(service_at[required],q[t]) for t in ("lo","hi")])
            if at > q["hi"]:
                match["early_observed" if row["observed"] else "agree"] += 1
            elif at <= q["lo"]:
                match["agree" if row["observed"] else "late_observed"] += 1
            else:
                match["straddles"] += 1
        else:
            match["hot"] += 1
        if row["observed"] != row["modeled"]:
            changed.append(i)
            row.update(release=releases[required],
                       shift_to_poll=difference(segments(actual,q["lo"]),segments(model,p["lo"])),
                       shift_to_cut=difference(segments(actual,row["actual_cut"]),
                                               segments(model,row["forecast_cut"])))
    if changed != sorted(score["lost"]+score["gained"]):
        raise ValueError("different carry changes")
    # A 50 us delay is requested for each idle poll. Separate that nominal
    # component from unmarked time without calling the remainder CPU service.
    waits = sum(p["reason"]=="idle" for p in polls)
    if arm["count"]["idle"] % IDLE_COUNT:
        raise ValueError("unexpected model wait")
    return dict(case=case["case"], profile=service.name, changed=changed,
                decisions=rows, reanchored=match, releases=releases, pi_delta=residual,
                retained_delta=envelopes, dat_interval_percent=limits,
                outside_visibility=sum(not lo <= 0 <= hi
                                       for lo,hi in (r["error_interval"] for r in releases.values())),
                polls=[len(mpolls),len(polls)], wait_calls=[arm["count"]["idle"]//IDLE_COUNT,waits],
                unmarked_less_nominal=case["unmarked_count"]-waits*IDLE_COUNT,
                error=score["error"], publications=score["posts"])


def study(root, *, rank=False):
    def read(rel):
        return json.loads((root/rel).read_bytes())
    part = "rank" if rank else "handoff"
    path = f"console-cycle-20261227/v6/{part}/"
    capture = read(path+"measured/comparison.json")
    scores = read(path+"measured/score.json")
    if rank:
        from .v6_rank_handoff import selected
        trace = read(path+"prediction/forecast.json")
        comparisons = [dict(profile=k,details=v) for k,v in scores["details"].items()]
    else:
        trace = read("v6-list-handoff-20261227/trace.json")
        comparisons = scores["pairs"]
    services = profiles(read("chain-resident-watch-measured/comparison.json"),
                        read("chain-resident-measured/comparison.json"))
    cases = {c["case"]:c for c in capture["cases"]}
    result, metrics = {}, {}
    for profile,service in zip(comparisons,services,strict=True):
        if profile["profile"] != service.name or not capture["timing_usable"]:
            raise ValueError("incompatible handoff")
        for key,s in profile["details"].items():
            name = s["case"]
            config = trace["profiles"][service.name]
            arm = config[key] if rank else config["arms"][key]
            pages = selected(trace["pages"], trace["slots"][key]) if rank else trace["pages"]
            d = result[name] = diagnose(cases[name],arm,s,service,pages,scratch=trace.get("scratch",SCRATCH))
            metrics[name+"_changed"] = len(d["changed"])
            metrics[name+"_new_pi"] = d["pi_delta"].get("new",0)
            metrics[name+"_unmarked_less_nominal"] = d["unmarked_less_nominal"]
            for i in d["changed"]:
                r = d["decisions"][i]
                metrics[f"{name}_{i}_slack"] = r["calendar_slack"][1]
    return dict(cases=result,metrics=metrics,units="demand-relative Count except percentages, IDs and counts",
                scope="Conditional fixed-calendar diagnostic. No demand DAT observations or price fit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--rank",action="store_true",help="use the ten equal-work prefix arms")
    parser.add_argument("--metrics",type=Path)
    args = parser.parse_args()
    result = study(args.root,rank=args.rank)
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
