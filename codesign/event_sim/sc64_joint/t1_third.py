"""Choose between two and three whole forecast pages on the same natural route.

The third page may finish after the attention window. Hold the wave until it
returns, including wrong forecasts. Compare with never issuing that page.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
import sys

from ..t1_natural import FORMATS, paired_inputs
from ..t1_packed import HEAD, PAGE, PI, SETUP, replay
from .ledger import check
from .t1_card import ATTENTION, SIZE, inputs, price_wave, profiles


def conditions(price,joint):
    cards = {p.name:p for p in profiles(price)}
    rates = {"base":PI}
    for width in ("16","64"):
        samples = [entry["pi"]["train_MBps"] for key,entry in joint["cases"].items()
                   if key.startswith("j"+width+"_")]
        check(len(samples)==2,"missing physical joint pair")
        rates[width] = fmean(fmean(x) for x in samples)*1e6
    for card,choices in (("donor",("base","64")),("ranked",("base","16","64")),
                         ("slow",("64",)),("stress",("64",))):
        for choice in choices:
            yield card+"_"+choice,cards[card],rates[choice]


def observe_waves(tape,hints,mib,kind,limit):
    """Replay prefill for residency. Only later steps can issue early jobs."""
    positions, pending = {}, []

    def wave(leases,blocks,cost,pools,free):
        pending.append((tuple(leases),cost["forecast_grants"]))

    def capture(case,stop,label,tally):
        if label.startswith("later:"):
            check(len(pending)==12 and all(len(v)==4 for v,n in pending),"wrong layer count")
            fixed = tally["pi_B"]-sum(len(v)*SIZE for v,n in pending)
            check(fixed>0,"missing fixed PI")
            positions[case,label] = (fixed,tally["grant_s"]+tally["seam_s"],pending[:])
        pending.clear()

    replay(tape,hints,mib,kind=kind,observe=capture,observe_wave=wave,forecast_limit=limit)
    return positions


def compare_waves(two,three):
    """A new grant can only turn a cold miss into a partial hit."""
    a,n = two
    b,m = three
    check(n==min(m,2) and 0<=m<=3 and len(a)==len(b),"wrong early post count")
    used = 0
    for left,right in zip(a,b,strict=True):
        check(left.key==right.key and left.tail==right.tail and
              left.prefix%PAGE==right.prefix%PAGE==0,"changed physical tail or rank")
        if left.ready_B!=right.ready_B:
            check((left.ready_B,right.ready_B)==(0,PAGE),"changed admission")
            used += 1
    check(used<=m-n,"benefit without an extra grant")
    return m-n,used


def score(left,right,cases):
    check(left.keys()==right.keys(),"different later positions")
    rows = {}
    for tag,profile,pi in cases:
        delta = ATTENTION*PI/pi-SETUP-3*(HEAD+profile.seconds(256))
        rows[tag] = dict(pi_Bps=pi,three_margin_s=delta)
    outcomes = defaultdict(Counter)
    for key,(fixed,fee,waves) in left.items():
        other,larger,full = right[key]
        check(fixed==other,"changed fixed traffic")
        counts = [compare_waves(x,y) for x,y in zip(waves,full,strict=True)]
        posted,used = map(sum,zip(*counts))
        # Each useful forecast replaces one demand job; only waste adds a fee.
        check(abs(larger-fee-(posted-used)*HEAD)<1e-10,"inconsistent forecast fees")
        for tag,profile,pi in cases:
            t2,t3 = fixed/pi+fee,fixed/pi+larger
            spill = 0.
            for (a,n),(b,m) in zip(waves,full,strict=True):
                hold = price_wave(b,profile,"both",None,m,pi)
                t3 += hold["elapsed_s"]
                if n==m:
                    t2 += hold["elapsed_s"]
                else:
                    lean = price_wave(a,profile,"both",None,n,pi)
                    t2 += lean["elapsed_s"]
                    spill += hold["spill_s"]-lean["spill_s"]
            outcomes[tag,key[0]].update(positions=1,posted=posted,useful=used,waste_B=(posted-used)*PAGE,
                two_s=t2,three_s=t3,saved_s=t2-t3,spill_s=spill,
                wins=int(t3<t2-1e-10),losses=int(t3>t2+1e-10),miss_two=int(t2>1.2),miss_three=int(t3>1.2))
    return rows,outcomes


def summarize(counts):
    n,issued = counts["positions"],counts["posted"]
    return dict(counts,mean_two_s=counts["two_s"]/n,mean_three_s=counts["three_s"]/n,
                mean_save_s=counts["saved_s"]/n,mean_spill_s=counts["spill_s"]/n,
                break_even_s=(counts["saved_s"]+counts["spill_s"])/issued if issued else None)


def evaluate(tapes,parent,variants):
    paired_inputs(tapes)
    capacities, metrics = {}, {}
    for mib in (48,56):
        controls = parent["capacities"][str(mib)]["requests"]
        capacities[mib] = {}
        for arm,kind in FORMATS.items():
            trials = [observe_waves(*tapes[arm],mib,kind,n) for n in (2,3)]
            meta,outcomes = score(*trials,variants)
            groups = defaultdict(Counter)
            request = defaultdict(dict)
            for pair in controls:
                name = pair["case"]
                check(abs(outcomes["donor_base",name]["three_s"]-pair[arm+"_both_later_s"])<1e-8,
                      "changed natural control")
                for tag,profile,pi in variants:
                    counter = outcomes[tag,name]
                    check(counter["positions"]==pair[arm+"_decisions"]-1, "terminal alignment")
                    request[name][tag] = counter
                    for cohort in ("all",pair["group"]):
                        groups[tag,cohort].update(counter)
            totals = {}
            for (tag,cohort),counter in groups.items():
                rec = summarize(counter)
                totals.setdefault(tag,{})[cohort] = rec
                if cohort in ("all","lf_lf"):
                    for field in ("mean_save_s","mean_three_s","mean_two_s","mean_spill_s","break_even_s"):
                        metrics[f"{mib}_{arm}_{tag}_{cohort}_{field}"] = rec[field]
            capacities[mib][arm] = dict(cohorts=totals,requests=request)
    return dict(capacities=capacities,conditions=meta,metrics=metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent","price","timed","joint","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    parent = json.loads(args.parent.read_text())
    tapes = {a:[json.loads(sys.stdin.readline()) for _ in range(2)] for a in FORMATS}
    for arm,(_,forecast) in tapes.items():
        check(forecast["native_zhash"]==parent["source_zhash"][arm+"_k-routes.json"],"forecast mismatch")
    cases = list(conditions(inputs(args.price,args.timed),json.loads(args.joint.read_text())))
    result = evaluate(tapes,parent,cases)
    with args.out.open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
