"""Bind issue27 costs to matched prefix schedules on the same host clock.

Use the older replay as a row-level control. Never add its gains to these
results. The scored quantity is elapsed difference at fixed non-expert work.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from .v6_packed_results import BASE, DEFAULT, DONORS, comparison, details, layout, read
from .v6_packed_replay import issue_prices
from .v6_schedule import MS

FILES=("paired","uncertainty","slow","empty","moved","nolines","manual","exposure")
TARGETS=(BASE,"slots62","seven193",DEFAULT,"seven219")


def check_cohort(data,reference):
    if any(data[k]!=reference[k] for k in ("cohort","prompts","fields")):
        raise ValueError("different route histories")
    if (len(data["cohort"])!=508 or len(data["prompts"])!=7 or
            {f for f,s in data["cohort"]}!=set(range(7)) or
            any(data["prompts"][f]+s+1>128 for f,s in data["cohort"])):
        raise ValueError("need the matched c128 V8 histories")


def bill(arm,calibration):
    """Verify the new host charges independently of elapsed outcomes."""
    a=arm["terms"]
    n=len(arm["rows"])
    counts={k[5:]:v for k,v in a.items() if k.startswith("left_") and v}
    second=0 if calibration is None else sum(
        count*calibration.second[27648,int(key)] for key,count in counts.items())
    lookup=0 if calibration is None else calibration.lookup*a["address_reads"]
    if (n==0 or a["second_cost"]!=second or a["address_cost"]!=lookup or
            sum(counts.values())!=a["matched_second"] or a["matched_second"]>a["reentries"]
            or a["reentry_fee"] or not 0<=a["address_reads"]<=n*48):
        raise ValueError("an issue fee is missing or counted twice")
    return dict(by_first_bytes=counts,unmatched=a["reentries"]-sum(counts.values()),
                address_reads=a["address_reads"],handoffs=sum(counts.values()),
                address_ms=lookup*MS/n,increment_ms=second*MS/n,**details(arm))


def score(directory):
    old=read(directory.parent/"hybrid-order.json")
    observed=read(directory/"physical/score.json")
    cases=defaultdict(dict)
    reports={}
    metrics={}
    for file in FILES:
        data=read(directory/(file+".json"))
        check_cohort(data,old)
        if data["issue"]!=observed["price"]:
            raise ValueError("wrong timing observation")
        for key,row in data["results"].items():
            donor,arm,media,policy,frame,order,wire,inline,scenario=key.split("/")
            expected=("exposure39" if file=="nolines" else "exposure8",
                      "0" if file=="exposure" else "1","low",
                      "-1" if file=="manual" else "center","inline0")
            if (policy,frame,order,wire,inline)!=expected:
                raise ValueError("unexpected timing comparison")
            if data["arms"][arm]!=old["arms"][arm]:
                raise ValueError("different address map")
            summary=bill(row,issue_prices(observed,scenario))
            group=(donor,file,int(media),scenario)
            if arm in cases[group]:
                raise ValueError("duplicate timing arm")
            cases[group][arm]=(row,summary)
            if scenario=="legacy":
                ref=old["results"][key.rsplit("/",1)[0]]
                if (any(row[k]!=v for k,v in ref.items() if k!="terms")
                        or any(row["terms"][k]!=v for k,v in ref["terms"].items())):
                    raise ValueError("original control changed")
    cohort=old["cohort"]
    for donor in DONORS:
        def get(arm,file="paired",level="center",media=0):
            return cases[donor,file,media,level][arm]
        def arm(k,level="center"):
            return get(k,level=level)[0]
        def delta(a,b):
            return comparison(cohort,a,b)
        base=arm(BASE)
        main=arm(DEFAULT)
        if (get(BASE)[1]["unmatched"] or not get(BASE)[1]["handoffs"] or
                get(DEFAULT)[1]["handoffs"] or layout(old["arms"][DEFAULT])["moved"]):
            raise ValueError("unmatched handoffs or relocated starts")
        for k in TARGETS:
            for level in ("legacy","direct"):
                ref=arm(k,level)
                if (any(a[1:]!=b[1:] for a,b in zip(ref["rows"],arm(k)["rows"],strict=True)) or
                        any(ref[x]!=arm(k)[x] for x in ("admissions","rdram","terminals"))):
                    raise ValueError("issue price changed the schedule's payload or hits")
        effect={k:dict(inputs=get(k)[1],vs_aligned=delta(base,arm(k)),
                       old_to_direct=delta(arm(k,"legacy"),arm(k,"direct")),
                       direct_to_indexed=delta(arm(k,"direct"),arm(k)))
                for k in TARGETS}
        sensitivity={}
        for (d,file,media,level),group in list(cases.items()):
            if d!=donor:
                continue
            name=f"{file}/{media}/{level}"
            rows={k:delta(group[BASE][0],r[0]) for k,r in group.items() if k!=BASE}
            if "seven193" in group:
                rows["213_vs_193"]=delta(group["seven193"][0],group[DEFAULT][0])
            if "seven219" in group:
                rows["219_vs_213"]=delta(group[DEFAULT][0],group["seven219"][0])
            sensitivity[name]=rows
        # Include the stronger comparison where the simple aligned control has
        # a direct pointer, while the irregular candidate pays every lookup.
        conservative=delta(arm(BASE,"direct"),main)
        stress=delta(arm(BASE,"direct"),get(DEFAULT,"uncertainty","tail")[0])
        primary=delta(base,main)
        reports[donor]=dict(primary=primary,accounting=effect,sensitivity=sensitivity,
                            candidate_only=conservative,candidate_only_tail=stress,
                            vs_193=delta(arm("seven193"),main),
                            before=delta(arm(BASE,"legacy"),arm(DEFAULT,"legacy")),
                            extra6=delta(main,arm("seven219")),
                            moved_invalid=delta(get(DEFAULT,"moved")[0],get("seven219","moved")[0]))
        for key,value in dict(saved_ms=primary["mean_ms"],first_ms=primary["first_ms"],
                positions_improved=primary["improved"],same_space_ms=effect["slots62"]["vs_aligned"]["mean_ms"],
                paid_candidate_ms=conservative["mean_ms"],paid_tail_ms=stress["mean_ms"],
                gain_vs193_ms=reports[donor]["vs_193"]["mean_ms"],
                handoffs=get(BASE)[1]["handoffs"],address_cost_ms=get(DEFAULT)[1]["address_ms"],
                aligned_correction_ms=effect[BASE]["old_to_direct"]["mean_ms"]).items():
            metrics[donor+"_"+key]=value
    return dict(units="Positive ms saved per decode step. Fold totals in ms per prompt.",
                cohort=cohort,prompts=old["prompts"],calibration=observed["price"],
                scenarios=reports),metrics


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    root=p.parse_args().directory
    result,metrics=score(root)
    for name,record in (("score.json",result),("tracking-metrics.json",metrics)):
        (root/name).write_text(json.dumps(record,allow_nan=False,indent=2)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.45
