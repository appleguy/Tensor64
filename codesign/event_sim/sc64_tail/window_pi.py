"""Separate transport-guest PI timing from v6 compute and address sensitivity.

All fits are in guest Count. VI_CURRENT is an entry covariate, not a measured
clock or a claim that scanout owns a particular DRAM destination.
"""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import linear_regression, mean, median

from .window_score import ARMS, SECOND
from ..v6_schedule import LAYERS, MS, profiles
from ..v6_window import attention, fragments, window, TICKS

FIELD = 525
HALF = 1491  # approximate Count / half-line, checked against endpoint samples
MIB = 1 << 20
CONTROLS = ("pooled", "phase_only", "address_only", "placed")


def duration(p):
    return p["join_hi"]-p["len_lo"]


def split(pi):
    return pi[:29], pi[29:]


def fit(cases):
    """First occurrence of each arm only. No tuning on the mirrored pass."""
    points = [(c, p) for c in cases for p in c["pi"]]
    lower = [p for _,p in points if p["dram"]+p["bytes"] <= MIB]
    base = linear_regression([p["bytes"] for p in lower], [duration(p) for p in lower])
    pooled = linear_regression([p["bytes"] for _,p in points], [duration(p) for _,p in points])
    # The long, upper-address transfers form two regimes. Locate the rising
    # and falling edges by fractional service on the transition fragments.
    upper = [(c, p, (duration(p)-base.intercept)/p["bytes"]-base.slope)
             for c,p in points if p["dram"] >= MIB and p["bytes"] >= 16384]
    extra = median(x for _,_,x in upper if x > .03)
    edges = [[], []]
    for c, p, x in upper:
        if not .1 < x/extra < .9:
            continue
        begin = (c["watch"]["vi_in"]+(c["post_count"]+p["len_lo"])/HALF) % FIELD
        end = begin+duration(p)/HALF
        active = p["bytes"]*(x/extra)*(base.slope+extra)/HALF
        if (begin+end)/2 < FIELD/2:
            edges[0].append(end-active)
        else:
            edges[1].append(begin+active)
    # Charge the tight guest loop explicitly, with no CPU work overlapped.
    gaps = [q["launch_lo"]-p["join_hi"] for c in cases for seq in split(c["pi"])
            for p,q in zip(seq,seq[1:])]
    return dict(slope=base.slope, intercept=base.intercept, extra=extra,
                address_extra=mean(x for _,_,x in upper),
                pooled_slope=pooled.slope, pooled_intercept=pooled.intercept,
                phase=[round(median(x)) for x in edges], samples=edges,
                launch=mean(p["len_lo"]-p["launch_lo"] for _,p in points), gap=mean(gaps),
                first=mean(c["pi"][0]["launch_lo"] for c in cases),
                second=mean(c["pi"][29]["launch_lo"]-SECOND for c in cases))


def transfer(price, vi, start, address, size, mode, *, region=None):
    """Advance from predicted LEN with a piecewise byte rate across phase edges."""
    if mode == "pooled":
        return size*price["pooled_slope"]+price["pooled_intercept"]
    slope = price["slope"]
    low, high = region if region is not None else (MIB, address+size)
    below = 0 if mode == "phase_only" else min(size, max(0, low-address))
    affected = max(0, min(size, high-address)-below)
    if mode == "address_only":
        return size*slope+price["intercept"]+affected*price["address_extra"]
    above = size-below-affected
    now = start+below*slope
    left = affected
    lo, hi = price["phase"]
    # Each fragment takes <1 field. At most one active interval contributes.
    phase = (vi+now/HALF) % FIELD
    if phase >= hi:
        phase -= FIELD
    before = min(left, max(0, lo-phase)*HALF/slope)
    left -= before
    now += before*slope
    slow = min(left, (hi-max(lo, phase))*HALF/(slope+price["extra"]))
    return now-start+(left+above)*slope+slow*price["extra"]+price["intercept"]


def predicted_pieces(c, price, mode, *, region=None):
    """Yield predicted LEN and join without any observed piece times or VI outcomes."""
    now = price["first"]
    for j, seq in enumerate(split(c["pi"])):
        if j:
            now = max(SECOND, now)+price["second"]
        for i,p in enumerate(seq):
            now += price["launch"]+(price["gap"] if i else 0)
            start = now
            now += transfer(price, c["watch"]["vi_in"], now+c["post_count"],
                            p["dram"], p["bytes"], mode, region=region)
            yield start, now


def predict(c, price, mode):
    ends = [end for _,end in predicted_pieces(c, price, mode)]
    first = ends[min(29, len(ends))-1] if ends else price["first"]
    return [first, ends[-1] if len(ends)>29 else max(SECOND, first)+price["second"]]


def residuals(case, planned, forecast, price):
    pi = case["pi"]
    ends = [case["first_done"], case["second_done"]]
    if any(p["bytes"] != m["size"] or (p["cart"]-m["address"]) % 131072
           for p,m in zip(pi,planned["transfers"],strict=True)):
        raise ValueError("different page geometry")
    result = []
    for i, (seq, model) in enumerate(zip(split(pi),split(planned["transfers"]))):
        delta = dict(start=seq[0]["launch_lo"]-model[0]["lo"],
                     gaps=sum(q["launch_lo"]-p["join_hi"] for p,q in zip(seq,seq[1:]))
                          -sum(q["lo"]-p["hi"] for p,q in zip(model,model[1:])),
                     pre_len=sum(p["len_lo"]-p["launch_lo"] for p in seq)
                             -len(seq)*(price["launch"]-price["after_length"]),
                     len_join=sum(duration(p) for p in seq)-
                              sum(p["hi"]-p["wire"]+price["after_length"] for p in model))
        if sum(delta.values()) != ends[i]-model[-1]["hi"]:
            raise ValueError("PI residual does not close")
        result.append(dict(frozen=ends[i]-forecast["pi_ends"][i],
                           coupled=ends[i]-model[-1]["hi"], **delta))
    return result


def analyze(capture, forecast, original):
    cases = capture["cases"]
    if not (capture["timing_usable"] and capture["trace_usable"]
            and [c["case"] for c in cases] == [f"{a}_{i}" for i,a in enumerate(ARMS)]):
        raise ValueError("need 12 matched PI cases")
    price = fit(cases[:6])
    traces = []
    for c in cases:
        vi = c["watch"]["vi_in"]
        delta = (c["watch"]["vi_out"]-vi-c["wall_count"]/HALF+FIELD/2)%FIELD-FIELD/2
        ends = (c["first_done"], c["second_done"])
        diff = {mode:[t-f for t,f in zip(ends,predict(c,price,mode))]
                for mode in CONTROLS}
        costs = {name:residuals(c, original["schedules"][name]["plan"][0], forecast, prior)
                 for name, prior in original["transport"].items()}
        traces.append(dict(case=c["case"], n=len(c["pages"]), phase=vi, phase_error=delta,
                           ends=ends, errors=diff, costs=costs))
    metrics = dict(slope=price["slope"], extra=price["extra"],
                   max_phase_error=max(abs(c["phase_error"]) for c in traces))
    for mode in CONTROLS:
        for i in (0,1):
            metrics[f"mirror_{mode}_{i}_mae"] = mean(abs(t["errors"][mode][i]) for t in traces[6:])
    size_table = {}
    for n in (7,8):
        subset = [c for c in cases if len(c["pages"]) == n]
        for name in original["transport"]:
            for i in (0,1):
                rows = [r["costs"][name][i] for r in traces if r["n"] == n]
                for k in rows[0]:
                    metrics[f"{name}_{n}_{i}_{k}"] = mean(r[k] for r in rows)
        points = [p for c in subset for p in c["pi"]]
        for size in sorted({p["bytes"] for p in points}):
            obs = [p for p in points if p["bytes"] == size]
            prior = original["transport"]["resident1"]
            base = ceil(size*prior["slope"])+prior["join"]
            size_table[f"{n}_{size}"] = dict(samples=len(obs), cost=mean(map(duration,obs)),
                    residual=mean(map(duration,obs))-base, minimum=min(map(duration,obs))-base,
                    maximum=max(map(duration,obs))-base,
                    launch=mean(p["len_lo"]-p["launch_lo"] for p in obs))
        metrics[f"stage_post_{n}"] = mean(c["stage_count"]+c["post_count"] for c in subset)
    return dict(fit=price, cases=traces, metrics=metrics, sizes=size_table)


def wire_rates(fit, slots, *, limit=2*MIB, duty=None):
    """Sensitivity only. Weight each physical destination fragment by overlap.

    A constant duty factor avoids exposing future VI state to the solver.
    The observed guest loop intercept and its busy wait do not transfer.
    """
    if duty is None:
        lo, hi = fit["phase"]
        duty = (hi-lo)/FIELD
    if len(slots) != 2 or not 0 <= duty <= 1 or limit < MIB:
        raise ValueError("need two slots, valid interval and fractional exposure")
    rates = {}
    for layer in range(LAYERS):
        for band, (_, parts) in enumerate(fragments(layer)):
            address = slots[band % 2]
            for cart, size in parts:
                affected = max(0, min(address+size, limit)-max(MIB, address))
                rates[cart] = fit["slope"]+fit["extra"]*duty*affected/size
                address += size
    return rates


def coupled(result, original, score, services, slots):
    """Reprice only body timing. Prefix, lookup and wrap terms are invariant."""
    fit = result["fit"]
    lower, upper = (0x80000, 0x8e000), (0x180000, 0x18e000)
    layout = dict(original={}, lower=wire_rates(fit, lower),
                  resident_2m=wire_rates(fit, slots),
                  resident_extended=wire_rates(fit, slots, limit=8*MIB),
                  upper=wire_rates(fit, upper), active=wire_rates(fit, upper, duty=1))
    result["slots"] = dict(resident=slots, lower=lower, upper=upper)
    scenarios = result["scenarios"] = {}
    for s in services:
        control = original["schedules"][s.name]
        frozen = original["full_usb"][s.name]
        for name, rates in layout.items():
            price = dict(original["transport"][s.name], wire_rates=rates)
            plans = [attention(i, price) for i in range(LAYERS)]
            shift = (sum(p["count"] for p in plans)-control["fixed_count"])*MS
            study = scenarios.setdefault(name, {})[s.name] = dict(body_shift_ms=shift)
            result["metrics"][f"{s.name}_{name}_shift_ms"] = shift
            for pattern, media in score["media"].items():
                for stress in TICKS:
                    rows = study[pattern+"_"+stress] = {}
                    for n in (6,7,8):
                        size = str(n)
                        raw = media[s.name].get(size)  # six retains the original .290 law
                        costs = [window(s, p, n, stress, endpoints=raw) for p in plans]
                        delta = sum(c["count"]-prior[n]["count"] for c,prior in
                                    zip(costs,control["windows"],strict=True))*MS
                        previous = frozen[size]["actual"]
                        rows[n] = dict(gain_ms=previous["gain_ms"]+shift-delta,
                                       mean_ms=previous["elapsed_ms"]["mean"]+delta,
                                       p95_ms=previous["elapsed_ms"]["p95"]+delta,
                                       drain_ms=sum(c["drain"] for c in costs)*MS,
                                       late=sum(c["late"] for c in costs),
                                       min_slack=min(c["slack"] for c in costs))
                        if pattern == "r" and stress == TICKS[0]:
                            result["metrics"][f"{s.name}_{name}_{n}_route_gain_ms"] = rows[n]["gain_ms"]


def treatment(price, pi):
    """First four bands, identical source sequence, crossed slots and VI entry."""
    ends = {}
    for label, addr in (("low", 0x80000), ("high", 0x180000)):
        for vi in (196,430):
            seq = []
            for p in pi:
                if p["band"] >= 4:
                    break
                offset = p["dram"]-0x3b000-p["band"]*0xd000
                seq.append(dict(p, dram=addr+p["band"]%2*0xe000+offset))
            c = dict(watch=dict(vi_in=vi), post_count=242, pi=seq)
            ends[f"{label}_{vi}"] = predict(c, price, "placed")[0]
    return ends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    early = "console-cycle-20261227/v6/early-window/"
    def read(name):
        return json.loads((args.root/name).read_text())
    original = read("v6-window-20261227/study.json")
    capture = read(early+"measured/comparison.json")
    result = analyze(capture, read(early+"forecast/forecast.json"), original)
    resident = read("chain-resident-measured/comparison.json")
    slots = [a & 0x1fffffff for a in resident["cases"][1]["buffers"]["addresses"]]
    services = profiles(read("chain-resident-watch-measured/comparison.json"), resident)
    coupled(result, original, read(early+"measured/score.json"), services, slots)
    result["first_four"] = treatment(result["fit"], capture["cases"][0]["pi"])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
