"""Price V6QO and the decode-only clean lease on matched ordered Broad64 tapes.

Keep the earlier measured K/V reference, the single/pair schedule, placement
alone, and unreduced grouped control. The first fill fee replaces its old
publication and observation costs once per request. Only the prompt cohort and
revealed launch state, never final output length or grades, choose operations.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean
import json

from . import v6_projection as projection
from .v6_early_score import contrast
from .v6_resource_score import MS, read
from .v6_value_layout import ALL, PHASE, adjust, clocks, group_costs, load_case
from .v6_k3_calendar import TRAFFIC, WALL


def propagation(old, new):
    a, b = old["rows"], new["rows"]
    if not a or len(a) != len(b):
        raise ValueError("unpaired positions")
    saved, waits = [], []
    for x,y in zip(a,b,strict=True):
        if x[:3] != y[:3] or x[7:] != y[7:]:
            raise ValueError("different routes or expert waits")
        saved.append(x[3]-y[3])
        waits.append(y[6]-x[6])
    # Hold the readout fixed on both sides of this subtraction. Its signed
    # calibration belongs to the per-request join in evaluate().
    by_term = {k:old["wall_ms"].get(k,0)-new["wall_ms"].get(k,0)
               for k in old["wall_ms"].keys() | new["wall_ms"].keys()}
    if abs(sum(by_term.values())-fmean(saved)/MS)>1e-6:
        raise ValueError("position breakdown differs from outer clock")
    return dict(wins=sum(x>0 for x in saved), losses=sum(x<0 for x in saved),
                ties=saved.count(0), positions=len(a),
                saved_ms=fmean(saved)/MS, lost_to_wait_ms=fmean(waits)/MS,
                best_ms=max(saved)/MS, worst_ms=min(saved)/MS,
                term_savings_ms={k:by_term[k] for k in sorted(by_term) if abs(by_term[k])>1e-8})


def _slice(directory, name):
    """Read only one large ledger at a time."""
    data, signed=load_case(directory,"body","stripe32" if name=="previous" else "scheduled")
    projection.check_value_layout(data["prompt_value"],data["decode_value"])
    if name!="previous" and data["decode_value"]["mode"]!="scheduled":
        raise ValueError("unmatched ordered FP32 reader")
    native=read(directory/"body.json.gz")["policies"][ALL]
    return data,signed,native


def evaluate(root,controls,comparison="owned"):
    color=root/"body/value/exact/decode/ordered/qk/stripe/physical/color"
    folder=color/"idle/train/scheduled/calendar"
    anchors={}
    if comparison=="owned":
        dirs={"previous":color/"calendar/low",
              **{k:folder/k for k in ("scheduled","phase3","aligned","full","reduced")}}
        seq=("previous","scheduled","aligned","full","reduced")
        samples={"phase3":3,"full":12,"reduced":12}
        scope=("V6QO through O0 join only. O tag fees from Q0 maintenance, exact masks from V6D. "
               "Q4 constants, profile switches and complete layer contention remain to validate.")
    elif comparison=="layer":
        dirs={"previous":folder/"reduced","full":folder/"layer-f","reduced":folder/"layer-r",
              "ratio":folder/"layer-ratio"}
        seq=("previous","full","reduced")
        samples=dict.fromkeys(dirs,12)
        anchors={"full":("f","point"),"reduced":("r","point"),"ratio":("r","ratio")}
        measured=read(folder.parent/"owned/ordered/physical/score.json")
        scope=("V6QL joined inputs through O11, relative recut estimates off L3, live 34 measured. "
               "The ratio arm is a sensitivity over live 1..64. No prompt or route change.")
    elif comparison=="concurrent":
        dirs={"previous":folder/"reduced","integrated":folder/"layer-r",
              "serial":folder/"concurrent-r","reduced":folder/"concurrent-c"}
        seq=("previous","integrated","serial","reduced")
        samples=dict.fromkeys(dirs,12)
        anchors={"integrated":("r","point"),"serial":("r","point"),"reduced":("c","point")}
        measured=read(folder.parent/"owned/ordered/concurrent/physical/score.json")
        integrated=read(folder.parent/"owned/ordered/physical/score.json")
        scope=("V6QC serial and concurrent reduced transfer. Each autonomous layer pays the "
               "worker upload. O1..O11 recut and position differences remain simulated. "
               "Prior best V6QO and integrated V6QL preserve the identical prompt and expert jobs.")
    elif comparison=="context":
        dirs={"previous":folder/"concurrent-c","serial":folder/"context-r","reduced":folder/"context-c"}
        seq=("previous","reduced")
        samples=dict.fromkeys(dirs,12)
        curve=read(folder.parent/"owned/ordered/context/physical/score.json")
        anchors={"previous":("c","point"),"serial":("r","context",curve),"reduced":("c","context",curve)}
        measured=read(folder.parent/"owned/ordered/concurrent/physical/score.json")
        scope=("V6QC matched serial and concurrent through O11, one upload per worker layer. "
               "V6QX replaces the reader term alone. Interpolate between measured live lengths "
               "with distinct 64 and 65 anchors. QK, softmax and AV shares remain estimates. "
               "Compare previous point calibration separately from concurrency.")
    elif comparison=="distribution":
        dirs={"previous":folder/"concurrent-c","synthetic":folder/"context-c",
              "control":folder/"qd-c-control","serial":folder/"qd-r-regular","reduced":folder/"qd-c-regular"}
        seq=("previous","synthetic","control","reduced")
        samples=dict.fromkeys(dirs,12)
        base=folder.parent/"owned/ordered"
        qx=read(base/"context/physical/score.json")
        qd=read(base/"context/branch/matched/physical/score.json")
        anchors={"previous":("c","point"),"synthetic":("c","context",qx),
                 "control":("c","qd-control",qd),"serial":("r","qd-regular",qd),
                 "reduced":("c","qd-regular",qd)}
        measured=read(base/"concurrent/physical/score.json")
        scope=("V6QC through O11 with upload charged. Only paired attention uses V6QD q or r "
               "reader durations, linearly interpolated at actual decode lengths. The q control "
               "replays the V6QX distribution at the new link. The r fixture avoids skipped "
               "exponentials. This changes time estimation, with all scored outputs held fixed. "
               "Previous is the point clock. Serial isolates concurrency at r. Shares within the "
               "reader and transfer beyond the measured layer are modeled.")
    else:
        raise ValueError("unknown ordered comparison")
    observation=read(folder.parent/"owned/score.json")
    fees=group_costs(read(root/"attention/append/readout-idle/integrated/contention/score.json"))
    judgments=read(controls)["models"]["v6-body"]["cases"]
    grade=None
    ledgers={d:{} for d in ("resident1","resident6")}
    for name,directory in dirs.items():
        data,signed,native=_slice(directory,name if comparison=="owned" else "scheduled")
        grade=grade or signed["grade"]
        for donor,record in ledgers.items():
            this=native[donor]
            decode=this["decoded"]
            body=decode["results"][f"retain38/{donor}/signed-d"]
            stats=body["means"]
            prior=record.get("previous")
            if (signed["grade"]!=grade or prior and decode["lengths"]!=prior["lengths"]
                    or stats.get("owned_windows",0)!=samples.get(name,0)
                    or stats["body_bytes"] != 12*projection.LAYER
                    or stats.get("layer_windows",0)!=(12 if name in anchors else 0)
                    or stats["body_requests"] != (458 if anchors or name in ("aligned","full","reduced") else 472)):
                raise ValueError("different physical layout or cohort for "+name)
            if name in samples:
                cal=dict(decode["projection"],decode_value=decode["decode_value"])
                actual=cal.pop("owned")
                if name in anchors:
                    panel=integrated if name=="integrated" else measured
                    expected=projection.v6_layer_window.install(cal,panel,*anchors[name])["owned"]
                else:
                    expected=projection.v6_owned_window.install(cal,observation,"f" if name=="full" else "r")["owned"]
                if (json.dumps(expected,sort_keys=True)!=json.dumps(actual,sort_keys=True)
                        or round(stats["owned_lease"]*len(body["rows"]))!=
                           sum(r[1]==1 for r in body["rows"])*actual["lease"]):
                    raise ValueError("stale measured window or duplicated clean lease")
            arm=data["results"][donor][ALL]
            fills=arm["first_fills"]
            rows=signed["donors"][donor]["arms"]
            turns=[adjust(t,fills[t["id"]],fees[0]) for t in rows["strips"]["turns"]]
            if prior and (prior["fills"]!=fills or any(
                    prior["traffic"][k]!=arm["summary"][k] for k in TRAFFIC)):
                raise ValueError("changed SD, PI volume or first-prediction fills")
            record[name]=dict(rows=body["rows"], lengths=decode["lengths"],
                wall_ms=body["wall_ms"], turns=turns, fills=fills,
                traffic={k:arm["summary"][k] for k in (*TRAFFIC,*WALL,"land_bytes","hint_ms")},
                waits=arm["waits"], slots={k:stats.get(k,0) for k in
                    ("body_requests","body_bytes","owned_windows","lift_terminal","owned_lease",
                     "layer_windows","output_recut","output_anchor") if k in stats})
            if name=="reduced":
                for label,turns in (("fixed",rows["fixed"]["turns"]),("phase",rows[PHASE]["turns"]),
                                    ("stress",[adjust(t,fills[t["id"]],fees[1]) for t in rows["strips"]["turns"]])):
                    record[label]=dict(turns=turns)
    results,metrics={},{}
    for donor,records in ledgers.items():
        new=records["reduced"]
        summaries, diffs, detail={}, {}, {}
        for name,entry in records.items():
            turns=entry["turns"]
            summaries[name]=clocks(turns,grade)
            metrics.update({f"{donor}_{name}_{k}":v for k,v in summaries[name].items()})
            if name=="reduced":
                continue
            delta=contrast(turns,new["turns"],judgments)
            diffs[name]=delta
            metrics.update({f"{donor}_vs_{name}_{k}":v for k,v in delta["summary"].items()})
            if name in dirs:
                prop=propagation(entry,new)
                old={t["id"]:t for t in turns}
                prompt=fmean(old[t["id"]]["prefill_ms"]-t["prefill_ms"] for t in new["turns"])
                if abs(prompt+prop["positions"]*prop["saved_ms"]/64-delta["summary"]["mean_ms"])>1e-5:
                    raise ValueError("lost or duplicated prediction")
                detail[name]=dict(prop,prompt_saved_ms=prompt)
                if any(abs(prop["term_savings_ms"].get(k,0))>1e-6 for k in ("expert_work","expert_exposed","expert_idle_wait")):
                    raise ValueError("expert work changed")
        stages={a+"_to_"+b:contrast(records[a]["turns"],records[b]["turns"],judgments)["summary"]
                for a,b in zip(seq,seq[1:])}
        metrics.update({f"{donor}_{k}_ms":v["mean_ms"] for k,v in stages.items()})
        results[donor]=dict(summary=summaries,contrasts=diffs,stages=stages,terms=detail,
            turns=new["turns"],comparators={name:{k:records[name][k] for k in ("traffic","waits","slots")}
                                           for name in dirs})
    return dict(evidence="SIM-CONDITIONAL",grade=grade,policy=ALL,fees=fees,results=results,
                metrics=metrics,scope="Ordered FP32 V, live per-request replay. Clean lease once after prompt retirement. "+scope)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("controls",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--comparison",choices=("owned","layer","concurrent","context","distribution"),default="owned")
    a=p.parse_args()
    info=evaluate(a.root,a.controls,a.comparison)
    a.out.write_text(json.dumps(info,allow_nan=False,separators=(",",":"))+"\n")
    for donor, row in info["results"].items():
        print(donor,{k:round(v["mean_s"],5) for k,v in row["summary"].items()})


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.227
