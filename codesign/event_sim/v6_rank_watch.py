"""Separate SD service, publication, legal visibility and polling in a rank sweep.

Keep early and demand epochs separate. Compare the frozen full forecast with
conditional measurements. Paired on/off differences measure the cost of the
instrumented treatment in this binary, not all changes since the prior build.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .v6_handoff_decisions import diagnose
from .v6_handoff_score import compare
from .v6_rank_handoff import ORDER, CONTRASTS, SLOTS, selected, read
from .v6_schedule import profiles, MS


def category(lo, hi, interval, observed):
    """Only claim a contradictory decision when the intervals do not overlap."""
    a,b = interval
    if a > b or lo > hi:
        raise ValueError("reversed timing bracket")
    if a > hi:
        return "earlier" if observed else "match"
    if b <= lo:
        return "match" if observed else "later"
    return "ambiguous"


def raw_jobs(c, arm, decisions, service):
    # Traces use the time of the first early operations. All returned times
    # are relative to the start of demand, consistent with the prediction.
    zero = c["early_count"]
    capture = c["trace"]
    jobs = capture["jobs"]
    if (capture["problems"] or len(jobs) != arm["head"] or
            capture["origin_count"] != c["handoff"]["origin_count"]):
        raise ValueError("incomplete whole-queue trace or origin mismatch")
    raw = {}
    for row,d in zip(jobs[8:],arm["descriptors"],strict=True):
        idx = row["job"]
        if idx != d["job"] or not 8 <= idx < arm["head"]:
            raise ValueError("raw job identity mismatch")
        a,b = row["endpoint_count"]
        a -= zero
        b -= zero
        obs = decisions["releases"][idx+1]
        lo,hi = obs["visibility_interval"]
        if hi != row["observed_count"]-zero:
            raise ValueError("release is not the first advancing read")
        expected = obs["tail_adjusted"]-service.visibility
        act = (a+b)/2
        # First legal read gives an upper bound on the visibility delay.
        # Last read that still reported the old HEAD gives the lower bound.
        actual_dat = row["dat_ns"]*3/64
        raw[idx+1] = dict(job=idx, rank=d["rank"], sector=d["sector"], sectors=d["sectors"],
                          observed=hi, raw=[a,b], modeled=expected,
                          raw_error=act-expected, dat=actual_dat, gap=row["gap_ns"]*3/64,
                          dat_error=actual_dat-(d["end"]-d["start"]),
                          observation_lag=hi-act, admissible_delay=[max(0,lo-b),hi-a],
                          prior_miss=not lo <= obs["tail_adjusted"] <= hi,
                          measured_miss=not a+service.visibility <= hi or b+service.visibility < lo)
    return raw


def one(c, forecast, service, arm):
    label = c["arm"]
    score = compare(c,arm,slots=SLOTS[label])
    pages = selected(forecast["pages"],SLOTS[label])
    check = diagnose(c,arm,score,service,pages,scratch=forecast["scratch"])
    measured = score["observed"]
    if len(check["decisions"]) != 108:
        raise ValueError("missing candidate edges")
    out = dict(case=c["case"],arm=label,record=c["watch"]["on"],block=c["block"],
               profile=service.name,measured=measured,error=score["error"],
               wrong=len(check["changed"]),conditions=check["reanchored"])
    if not out["record"]:
        return out
    raw = raw_jobs(c,arm,check,service)
    where = {}
    for band,d in check["decisions"].items():
        need = d["required"]
        if need<=8:
            continue
        a,b = raw[need]["raw"]
        x,y = (d["actual_poll"][k] for k in ("lo","hi"))
        actual = d["observed"]
        delta = service.visibility
        before = raw[need]["modeled"]+delta
        where[band] = dict(required=need,observed=actual,read=[x,y],
                           prior=category(x,y,(before,before),actual),
                           raw=category(x,y,(a+delta,b+delta),actual),
                           retained=d["retained_head"])
    dat = sum(d["dat_error"] for d in raw.values())
    terminal = raw[arm["head"]]
    first = raw[9]
    # A telescoping identity for demand-start -> final advancing read.
    # It excludes the early list and accounts for the first command start.
    raw_shift = terminal["raw_error"]
    start_shift = first["raw_error"]-first["dat_error"]
    rest = raw_shift-dat-start_shift
    observed = terminal["observed"]
    lag = terminal["observation_lag"]
    if abs(observed-terminal["modeled"]-sum((dat,start_shift,rest,lag))) > 1e-6:
        raise ValueError("nonclosing raw timing partition")
    out.update(jobs=raw,decisions=where,events=c["trace"]["declared"],
               first_start_delta=start_shift,dat_delta=dat,gaps_delta=rest,
               raw_end_error=raw_shift,lag=lag,raw_end=observed-lag,
               demand_tail=measured["wall"]-observed)
    return out


def score(capture, forecast, reference, services):
    cases = capture["cases"]
    if (not capture["timing_usable"] or not capture["trace_usable"]
            or capture["mode"]!="image_c" or len(cases)!=20
            or any(c["buffers"]["addresses"]!=cases[0]["buffers"]["addresses"] for c in cases)):
        raise ValueError("complete paired recordings and common placement required")
    rows = []
    for i,(c,label) in enumerate(zip(cases,ORDER*2,strict=True)):
        if ((c["case"], c["arm"], c["watch"]["on"], c["block"]) !=
                (label+str(i),label,(i&1)^(i//10),i//10)):
            raise ValueError("wrong treatment or order")
        service = services[(i%10)//5]
        arm = forecast["profiles"][service.name][label]
        rows.append(one(c,forecast,service,arm))
    enabled = [r for r in rows if r["record"]]
    jobs = [j for r in enabled for j in r["jobs"].values()]
    decisions = [j for r in enabled for j in r["decisions"].values()]
    stats = dict(enabled=len(enabled),events_max=max(r["events"] for r in enabled),
                 complete=sum(len(r["jobs"])+8 for r in enabled),demand=len(jobs),
                 prior_miss=sum(j["prior_miss"] for j in jobs),
                 measured_miss=sum(j["measured_miss"] for j in jobs),
                 slot_decisions=len(decisions),raw_mae=mean(abs(j["raw_error"]) for j in jobs),
                 dat_mae=mean(abs(j["dat_error"]) for j in jobs),
                 raw_end_mae=mean(abs(r["raw_end_error"]) for r in enabled),
                 lag_mean=mean(r["lag"] for r in enabled),
                 delay_min=max(j["admissible_delay"][0] for j in jobs),
                 delay_max=min(j["admissible_delay"][1] for j in jobs))
    for key in ("prior","raw"):
        counts = Counter(d[key] for d in decisions)
        for flag in ("match","earlier","later","ambiguous"):
            stats[f"{key}_{flag}"] = counts[flag]
    groups = {}
    for arm in SLOTS:
        members = [r for r in rows if r["arm"]==arm]
        on = [r for r in members if r["record"]]
        off = [r for r in members if not r["record"]]
        combined = lambda r:r["measured"]["combined"]
        if {r["block"] for r in on}!={0,1} or {r["block"] for r in off}!={0,1}:
            raise ValueError("unbalanced mask comparison")
        g = groups[arm] = dict(on=mean(map(combined,on)),off=mean(map(combined,off)),
                              previous=reference["metrics"][f"observed_{arm}_combined"],
                              by_block=[combined(a)-combined(b) for a,b in zip(on,off,strict=True)])
        for key in ("first_start_delta","dat_delta","gaps_delta","raw_end_error","lag",
                    "raw_end","demand_tail"):
            g[key] = mean(r[key] for r in on)
        stats[arm+"_on_minus_off"] = g["on"]-g["off"]
    for label,(a,b) in CONTRASTS.items():
        for key in ("on","off","previous"):
            stats[label+"_"+key+"_ms"] = (groups[a][key]-groups[b][key])*MS
        stats[label+"_interaction_ms"] = stats[label+"_on_ms"]-stats[label+"_off_ms"]
    return dict(metrics=stats,groups=groups,cases=rows,
                scope="Raw timing uses enabled arms and demand-relative Count. All poll tests are conditional.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--metrics",type=Path)
    args = parser.parse_args()
    rank = args.root/"console-cycle-20261227/v6/rank"
    services = profiles(*(read(args.root/f"chain-resident{suffix}-measured/comparison.json")
                          for suffix in ("-watch","")))
    result = score(read(args.capture),read(rank/"prediction/forecast.json"),
                   read(rank/"measured/score.json"),services)
    if args.metrics:
        args.metrics.write_text(json.dumps(result["metrics"],indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.14.8
