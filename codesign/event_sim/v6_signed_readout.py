"""Replace *only* the terminal Q6 phase in matched V6 schedules.

A full readout is performed exactly once per prediction, including prediction
zero in prefill. No subsequent scheduling decision depends on that phase.
Use the firmware-matched supports for incoming ownership and for V6HS.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean
import json

from . import v6_tied as tied, v6_packet_turn as packet
from .v6_early_score import contrast
from .v6_resource_score import read, MS
from .v6_resource_limits import BASE
from .v6_resource_trace import validate


def write(root,name,data):
    (root/name).write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")


def replace_turn(turn,original,replacement):
    if turn["steps"]!=turn["generated"]-1 or turn["steps"]<0:
        raise ValueError("initial decision must be in prefill")
    if turn.get("first_fill_bytes",0) and (replacement["stats"]["workload"]!="strips"
            or replacement["count"]!=20416511):
        raise ValueError("prefill posts require the calibrated signed 32K strips")
    slot=lambda arm:arm["stats"]["setup"]+arm["stats"]["resident_claim"]
    change=replacement["count"]-original["count"]
    initial=change+slot(replacement)-slot(original)
    prompt=turn["prefill_ms"]+initial/MS
    follow=turn["decode_ms"]+turn["steps"]*change/MS
    total=prompt+follow
    if abs(total-turn["turn_ms"]-(initial+turn["steps"]*change)/MS)>1e-6:
        raise ValueError("turn does not close")
    return dict(turn,prefill_ms=prompt,decode_ms=follow,turn_ms=total)


def replace_trace(trace,original,plan):
    begin=trace["readout_start"]
    if (trace["ticks"]!=begin+original["count"] or trace["hz"]!=MS*1000
            or trace["layers"][-1]["end"]!=begin or any(w["end"]>begin for w in trace["waits"])
            or any(a<begin<b for a,b,_,_ in trace["spans"])):
        raise ValueError("readout not independent")
    spans=[row for row in trace["spans"] if row[0]<begin]
    spans.extend([begin+a,begin+b,res,label] for a,b,res,label in plan["spans"])
    ticks=begin+plan["count"]
    result=dict(trace,ticks=ticks,ms=ticks/MS,spans=sorted(spans,key=lambda x:x[0]),
                arm=trace["arm"]+"/signed-"+plan["stats"]["workload"],
                readout=plan["stats"],
                coverage_note=trace["coverage_note"]+" "+plan["evidence"])
    result["resources"]=validate(result)
    from .v6_attribution import annotate
    return annotate(result)


def calibrate(prior,panel):
    """Keep 16K separate from all V6 timings and all request lengths."""
    metrics={}
    heads={}
    for vocab in (32000,16384):
        base=tied.project(prior,base=BASE,vocab=vocab)
        def call(arm,pair=None):
            return tied.project(panel,arm,base=BASE,vocab=vocab,pair=pair,emit=True,setup_panel=prior)
        plans={arm:call(arm) for arm in ("dual","strips")}
        for arm,plan in plans.items():
            if (any(plan["stats"][k]!=base["stats"][k] for k in
                    ("requests","cart_bytes","pi_bytes","tail","full_bands","start","end"))
                    or sum(plan["terms"].values())!=plan["count"]):
                raise ValueError("changed packet geometry or unpriced phase")
            metrics[f"v{vocab}_{arm}_ms"]=plan["ms"]
            metrics[f"v{vocab}_{arm}_image"]=plan["terms"]["image"]
        delta=[call("dual",i)["ms"]-call("strips",i)["ms"] for i in range(4)]
        metrics.update({f"v{vocab}_legacy_ms":base["ms"],
                        f"v{vocab}_vs_legacy_ms":base["ms"]-plans["strips"]["ms"],
                        f"v{vocab}_saved_ms":plans["dual"]["ms"]-plans["strips"]["ms"],
                        f"v{vocab}_steady_low_ms":min(delta[1:]),f"v{vocab}_steady_high_ms":max(delta[1:])})
        heads[str(vocab)]=dict(legacy=base,**plans,paired_ms=delta)
    return heads,metrics


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("prior","panel","source","controls","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--policy",default="posted611")
    parser.add_argument("--against",nargs="+",default=(),help="rebase other schedules on identical signed strips")
    args=parser.parse_args()
    if set(args.against)&{"fixed","legacy","strips","dual",args.policy}:
        parser.error("choose distinct predecessor schedules")
    prior,panel=read(args.prior),read(args.panel)
    heads,metrics=calibrate(prior,panel)
    priced=heads["32000"]
    original=priced["legacy"]
    args.out.mkdir(parents=True,exist_ok=True)
    source=read(args.source/"score.json")
    judgments=read(args.controls)["models"]
    results={}
    for reader,data in source["arms"].items():
        trace=read(args.source/f"trace-{reader}-{args.policy}.json")
        results[reader]=dict(grade=data["grade"],donors={})
        # Charged list service is specific to the predecessor-free strip
        # windows. Neither the legacy nor dual clock includes those windows.
        seeded=any(t.get("first_fill_bytes",0) for cases in data["results"].values()
                   for t in cases[args.policy]["requests"]["full"]["turns"])
        head_arms=("strips",) if seeded else ("dual","strips")
        for arm in head_arms:
            out=replace_trace(trace,original,priced[arm])
            write(args.out,f"trace-{reader}-{arm}.json",out)
        for kind in args.against:
            alt=read(args.source/f"trace-{reader}-{kind}.json")
            write(args.out,f"trace-{reader}-{kind}.json",replace_trace(alt,original,priced["strips"]))
        for donor,cases in data["results"].items():
            base=cases[args.policy]
            full=base["requests"]["full"]["turns"]
            per_arm={}
            for kind in ("fixed",*args.against,args.policy):
                before=cases[kind]["requests"]["full"]["turns"]
                for arm in (head_arms if kind==args.policy else ("strips",)):
                    name=arm if kind==args.policy else kind
                    rows=[replace_turn(t,original,priced[arm]) for t in before]
                    score=packet.totals(rows,data["grade"])
                    expected=cases[kind]["summary"]["step_ms"]+priced[arm]["ms"]-original["ms"]
                    if abs(score["step_ms"]-expected)>1e-6:
                        raise ValueError("phase changed unrelated work")
                    values=dict(step_ms=score["step_ms"],mean_s=score["suite_s"]/len(rows),
                                first_s=fmean(t["prefill_ms"] for t in rows)/1000,
                                suite_s=score["suite_s"],**{j+"_s_per_full":v for j,v in score["seconds_per_complete"].items()})
                    if "first_fills" in cases[kind]:
                        m=cases[kind]["summary"]
                        for k in ("high","stress"):
                            values[k+"_s"]=values["mean_s"]+(m["fill_"+k+"_ms"]-m["fill_ms"])/1000
                    metrics.update({f"{reader}_{donor}_{name}_{k}":v for k,v in values.items()})
                    per_arm[name]=dict(summary=values,turns=rows)
            comparisons={}
            controls=("fixed",) if seeded else ("fixed","dual","legacy")
            for name in (*controls,*args.against):
                before=full if name=="legacy" else per_arm[name]["turns"]
                report=contrast(before,per_arm["strips"]["turns"],judgments["v6-"+reader]["cases"])
                if name in args.against:
                    matched=base["contrasts"].get(name)
                    if matched and abs(report["summary"]["mean_ms"]-matched["summary"]["mean_ms"])>1e-6:
                        raise ValueError("common terminal substitution changed the matched gain")
                comparisons[name]=report
                metrics.update({f"{reader}_{donor}_vs_{name}_{k}":v for k,v in report["summary"].items()})
            results[reader]["donors"][donor]=dict(arms=per_arm,contrasts=comparisons)
            print(reader,donor,per_arm["strips"]["summary"],flush=True)
    for vocab,group in heads.items():
        for arm in ("legacy","dual","strips"):
            group[arm].pop("spans")
    write(args.out,"score.json",dict(heads=heads,results=results,metrics=metrics,
          evidence="SIM-CONDITIONAL",source=str(args.source),policy=args.policy,
          rom_zhash=panel["rom_zhash"],legacy_zhash=prior["rom_zhash"]))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.109
