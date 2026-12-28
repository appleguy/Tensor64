"""Can an unused forecast page cheaply extend an already predicted expert?

On a temporary bypass only, the second page may be returned at the wave join.
An admission must still install a complete permanent tail. Never overwrite an
existing resident before knowing demand. Never consult future demand at issue.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

from ..t1_natural import FORMATS, paired_inputs
from ..t1_packed import HEAD, PAGE, replay
from .ledger import check
from .t1_card import inputs, price_wave
from .t1_ordered import fragments
from .t1_stream import BLOCKS, SIZE
from .t1_third import conditions


@lru_cache(None)
def split(phase):
    """Redirect the second logical page only. Rejoin the packed tail at 2P."""
    cut = 2*PAGE
    rows = [(b,t,s,min(end,cut)) for b,t,s,end in fragments(BLOCKS,0) if s<cut]
    rows.extend((b,t,max(s,cut),end) for b,t,s,end in fragments(BLOCKS,phase) if end>cut)
    check(rows[0][2]==0 and rows[-1][3]==SIZE and
          all(l[3]==r[2] for l,r in zip(rows,rows[1:])), "noncontiguous reader")
    return tuple(rows)


def select(layer,rank,before):
    """Only the incoming predicted ranks and prior residency are available."""
    candidates = [(layer,k) for k in rank if (layer,k) not in before][:3]
    return len(candidates), candidates[0] if 0<len(candidates)<3 else None


def effect(leases,selected,resident,spare):
    if selected is None:
        return "absent",leases,0
    check(spare%PAGE==0 and all(l.prefix!=spare for l in leases),"forecast page alias")
    for i,l in enumerate(leases):
        if l.key!=selected:
            continue
        check(l.ready_B==PAGE,"missing first grant")
        phase = l.tail%PAGE
        delta = len(split(phase))-len(fragments(BLOCKS,phase))
        advanced = list(leases)
        advanced[i] = l._replace(ready_B=2*PAGE)
        return ("admitted" if selected in resident else "bypass"),advanced,delta
    return "wrong",leases,0


def price(leases,n,state,advanced,delta,profile,pi):
    """Compare actual bypass use with an optimistic free admission remap."""
    base = price_wave(leases,profile,"both",None,n,pi)["elapsed_s"]
    if state=="absent":
        return Counter(control_s=base,trial_s=base,ideal_s=base)
    keep = state=="bypass"
    waste = price_wave(leases,profile,"both",None,n+1,pi)["elapsed_s"]+HEAD
    benefit = 0.
    if state!="wrong":
        # A successful extra grant displaces exactly one demand descriptor.
        faster = price_wave(advanced,profile,"both",None,n+1,pi)["elapsed_s"]+delta*HEAD
        benefit = waste-faster
    actual = waste-benefit if keep else waste
    return Counter(control_s=base,trial_s=actual,ideal_s=waste-benefit,
                   posted=1,bypass=int(keep),admitted=int(state=="admitted"),
                   wrong=int(state=="wrong"),waste_B=0 if keep else PAGE,
                   saved_s=base-actual,seams=delta if keep else 0,extra_jobs=int(not keep))


def evaluate(tapes,parent,trials,budgets=(48,56)):
    paired_inputs(tapes)
    results,metrics = {},{}
    for mib in budgets:
        results[mib] = {}
        for arm,kind in FORMATS.items():
            tape,forecast = tapes[arm]
            predictions = {r["case"]:r["forecasts"] for r in forecast["cases"]}
            baseline = parent["capacities"][str(mib)][arm]
            summary,requests = defaultdict(Counter),defaultdict(dict)
            pending = []

            def wave(leases,blocks,cost,pools,free):
                pool = pools[SIZE]
                prior = getattr(pool,"prior",frozenset())
                live = frozenset(pool.live)
                pool.prior = live
                check(blocks==BLOCKS and all((l.key in prior)==(l.ready_B==SIZE) for l in leases),
                      "lost previous wave binding")
                # All posted pages were popped from the end. With fewer than
                # three grants the untouched front page stays reserved here.
                spare = free[0]
                check(spare not in (p for p,t in pool.live.values()),"overwriting live page")
                pending.append((leases,cost["forecast_grants"],prior,live,spare))

            def position(case,stop,label,counters):
                if not label.startswith("later:"):
                    pending.clear()
                    return
                prediction = predictions[case][int(label.split(":")[1])-1]
                tally = {name:Counter() for name,profile,pi in trials}
                for order,(leases,n,prior,live,spare) in zip(prediction,pending,strict=True):
                    count,key = select(leases[0].key[0],order,prior)
                    check(n==count,"wrong forecast lookup")
                    state,advanced,seams = effect(leases,key,live,spare)
                    for name,profile,pi in trials:
                        tally[name].update(price(leases,n,state,advanced,seams,profile,pi))
                fixed = counters["pi_B"]-sum(len(group[0])*SIZE for group in pending)
                for name,profile,pi in trials:
                    row = tally[name]
                    common = fixed/pi+counters["grant_s"]+counters["seam_s"]
                    for key in ("control_s","trial_s","ideal_s"):
                        row[key] += common
                    row.update(positions=1,wins=int(row["saved_s"]>1e-10),losses=int(row["saved_s"]< -1e-10))
                    for cohort in ("all",stop):
                        summary[name,cohort].update(row)
                    requests[case].setdefault(name,Counter()).update(row)
                pending.clear()

            replay(tape,forecast,mib,kind=kind,observe=position,observe_wave=wave)
            for case,records in requests.items():
                for name,row in records.items():
                    ref = baseline["requests"][case][name]
                    check(abs(row["control_s"]-ref["three_s"])<1e-8 and
                          row["positions"]==ref["positions"],"changed third-page reference")
            groups = {}
            for (name,cohort),row in summary.items():
                check(row["bypass"]+row["wrong"]+row["admitted"]==row["posted"],"page census")
                n = row["positions"]
                rec = dict(row,mean_gain_s=row["saved_s"]/n,
                           ideal_gain_s=(row["control_s"]-row["ideal_s"])/n,
                           mean_waste_B=row["waste_B"]/n)
                groups.setdefault(name,{})[cohort] = rec
                for field in ("mean_gain_s","ideal_gain_s","mean_waste_B","wins","losses"):
                    metrics[f"{mib}_{arm}_{name}_{cohort}_{field}"] = rec[field]
            results[mib][arm] = dict(groups=groups,requests=requests)
    return dict(capacities=results,metrics=metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent","price","timed","joint","out"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    tapes = {a:[json.loads(sys.stdin.readline()) for _ in range(2)] for a in FORMATS}
    conditions_all = conditions(inputs(args.price,args.timed),json.loads(args.joint.read_text()))
    trials = [row for row in conditions_all if row[0] in ("donor_base","ranked_64","stress_64")]
    result = evaluate(tapes,json.loads(args.parent.read_text()),trials)
    with args.out.open("x") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")
