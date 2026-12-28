"""Compare early SD lists on matched complete V6 Broad64 requests.

Use only matched histories, unaltered post-attention routing, calibrated
whole command times and original per-request prompt admission. All misses,
changed admission and extra reads remain in the time and byte denominators.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import fmean, median

from . import v6_packet_turn as packet
from .v6_resource_score import MS, read, bind, service
from .v6_resource_trace import export

DONORS=packet.DONORS


def contrast(before,after,judgments=None):
    """Pair by request after replay. Grades never enter policy selection."""
    original={t["id"]:t for t in before}
    if (not original or len(original)!=len(before) or len(before)!=len(after)
            or original.keys()!={t["id"] for t in after}
            or judgments is not None and original.keys()!=judgments.keys()):
        raise ValueError("unmatched turn cohort")
    gains={}
    for row in after:
        name=row["id"]
        old=original[name]
        identity=("prompt","generated","steps","reason")
        if (any(old[k]!=row[k] for k in identity)
                or judgments is not None and any(old[k]!=judgments[name][k] for k in ("prompt","generated","reason"))):
            raise ValueError("different histories "+name)
        gains[name]=old["turn_ms"]-row["turn_ms"]
    losses=[k for k,v in gains.items() if v<0]
    result=dict(faster=sum(x>0 for x in gains.values()),slower=len(losses),
                tied=sum(x==0 for x in gains.values()),mean_ms=fmean(gains.values()),
                median_ms=median(gains.values()),worst_ms=min(gains.values()),best_ms=max(gains.values()))
    if judgments is not None:
        for judge in packet.JUDGES:
            full=[k for k in gains if judgments[k]["grades"][judge]=="F"]
            result[judge+"_full_slower"]=sum(gains[k]<0 for k in full)
            result[judge+"_full_faster"]=sum(gains[k]>0 for k in full)
    return dict(summary=result,turn_saved_ms=gains,slower_ids=losses)


def facts(d,donor):
    decoded=d["decoded"]
    # The extra grouped timing applies to one-row decode only. Keep all
    # common geometry and arithmetic fields in the prompt equality check.
    if "owned" in decoded.get("projection",{}):
        shared=dict(decoded["projection"])
        owned=shared.pop("owned")
        if decoded["decode_value"]["mode"]!="scheduled":
            raise ValueError("a grouped clock requires the matching V implementation")
        decoded=dict(decoded,projection=shared,owned=owned)
    total=d["total"]
    key=f"retain38/{donor}/signed-d"
    arm=decoded["results"][key]
    rows=arm["rows"]
    n=len(rows)
    w=arm["wall_ms"]
    reserve=service(arm)
    if (abs(total["early_all"]-n*arm["means"]["early_sectors"])>.01 or
            abs(total["demand"]-n*arm["means"]["demand_sectors"])>.01 or
            abs(total["prediction"]-n*w.get("prediction",0)*MS)>.01 or
            sum(row[3] for row in rows)!=round(n*MS*sum(w.values()))):
        raise ValueError("count, traffic or predictor mismatch")
    metrics=dict(positions=n,early_MB=total["early_all"]*512/n/1e6,demand_MB=total["demand"]*512/n/1e6,
                 unused_MB=(total["early_all"]-total["early_used"])*512/n/1e6,
                 sd_MB=reserve["sd_bytes"]/1e6,pi_MB=reserve["pi_bytes"]/1e6,
                 warm_pages=total["warm"]/n,commands=total["early_jobs"]/n,
                 demand_jobs=total["cold_jobs"]/n,pieces=total["pieces"]/n,admissions=total["admissions"]/n,
                 useful_pct=100*total["early_used"]/total["early_all"],
                 early_wait_ms=w["early_wait"],exposed_ms=w["expert_exposed"],idle_ms=w["expert_idle_wait"],
                 hint_ms=w.get("prediction",0),route_ms=w["router"],step_ms=sum(w.values()),
                 expert_ms=sum(v for k,v in w.items() if k.startswith("expert_"))+w["controller"],
                 activation_ms=w["activation"],image_ms=w["code"],posts_ms=w["early_publish"],
                 service_floor_ms=reserve["ideal_with_separate_head_ms"])
    if "joint_kv" in arm["means"]:
        metrics["joint_kv_per_step"]=arm["means"]["joint_kv"]
        metrics["joint_kv_windows"]=round(arm["means"]["joint_kv"]*n)
    for tag in ("dn4","dn6"):
        for term in ("activation","gate_checks","gate_ready","activation_prep_delta"):
            field=tag+"_"+term
            if field in total:
                metrics[field]=total[field]
                metrics[field+"_per_step"]=total[field]/n
    for term in ("shortened","short_lists","short_hits","handoffs","prep_moved","landings","land_bytes",
                 "row_checks","row_hits","order_layers","order_changed","order_fee","order_selector"):
        if term in total:
            metrics[term]=total[term]
    return arm,decoded,metrics


def charge_fills(turns,prompts,fills):
    """First prediction only. Even a stop at position zero pays for any posts."""
    if set(fills)!={t["id"] for t in turns} or len(turns)!=len(fills):
        raise ValueError("missing first-readout plans")
    for t in turns:
        row=fills[t["id"]]
        n=len(row["jobs"])
        count=row["count"]
        if (row["start"]!=prompts[t["id"]]["staged"]["counters"]["sd_jobs"]
                or row["cursor"]!=row["start"]+n or row["sectors"]!=111*n
                or count!=sum(row["terms"].values()) or "first_fill_ms" in t):
            raise ValueError("first readout starts at wrong ring phase or is already charged")
        delta=count/MS
        t.update(first_fill_ms=delta,first_fill_bytes=row["sectors"]*512,
                 prefill_ms=t["prefill_ms"]+delta,turn_ms=t["turn_ms"]+delta)
    values=list(fills.values())
    return dict(fill_jobs=fmean(len(row["jobs"]) for row in values),
                fill_unused=fmean(row["unused"] for row in values),
                fill_ms=fmean(row["count"] for row in values)/MS,
                fill_MB=fmean(row["sectors"] for row in values)*512/1e6,
                fill_wraps=sum(row["wraps"] for row in values),
                fill_polls=sum(row["polls"] for row in values),
                fill_misses=sum(row["misses"] for row in values),
                fill_drain_ms=fmean(row["drain"] for row in values)/MS,
                fill_high_ms=fmean(row["sensitivity"]["high"] for row in values)/MS,
                fill_stress_ms=fmean(row["sensitivity"]["stress"] for row in values)/MS)


def evaluate(root,folder,reader,*,prompt_dir=None,emit=(),body_prompt=None,against=(),judgments=None):
    from .v6_projection import check_value_layout
    tag,impl,grade_id=packet.ARMS[reader]
    grade=packet.judged(root.parents[4]/"broad64-20261227"/("v8-"+grade_id),reader)
    if judgments is not None:
        for judge in packet.JUDGES:
            if sum(item["grades"][judge]=="F" for item in judgments.values())!=grade["judges"][judge]["complete"]:
                raise ValueError("inconsistent blind grades")
    prompt_dir=prompt_dir or folder
    pf=read(body_prompt if reader=="body" and body_prompt else prompt_dir/("prefill-"+tag+".json.gz"))
    control=root/"prefill"/"retain"/"packet"/"dual"
    if reader=="a12":
        control=control/"a12"
    admission=read(control/"price.json")
    data=read(folder/(reader+".json.gz"))
    if data["reader"]!=reader or data["smoke"] or not pf["last_only"] or not pf["advance"]:
        raise ValueError("need a complete matched replay")
    results={}
    metrics={}
    for donor in DONORS:
        base,reference,orig=facts(data["policies"]["fixed"][donor],donor)
        key=f"retain38/{donor}/signed-d"
        if (admission["cohort"]!=[x["id"] for x in reference["lengths"]] or
                reference["projection"]["value"]!=impl or not reference["projection"]["long_first"]):
            raise ValueError("wrong cohort or precision")
        cases={}
        for name in dict.fromkeys(("fixed",*data["policies"])):
            donors=data["policies"][name]
            arm,dec,m=facts(donors[donor],donor)
            check_value_layout(pf.get("prompt_value"),dec.get("decode_value"))
            if dec["lengths"]!=reference["lengths"] or m["pi_MB"]!=orig["pi_MB"]:
                raise ValueError("changed histories or logical PI bytes")
            deltas=[]
            for a,b in zip(base["rows"],arm["rows"],strict=True):
                if a[:3]!=b[:3]:
                    raise ValueError("shifted step or live position")
                deltas.append((a[3]-b[3])/MS)
            m.update(saved_ms=fmean(deltas),median_saved_ms=median(deltas),
                     wins=sum(z>0 for z in deltas),losses=sum(z<0 for z in deltas),
                     sd_saved_MB=orig["sd_MB"]-m["sd_MB"],demand_saved_MB=orig["demand_MB"]-m["demand_MB"],
                     early_added_MB=m["early_MB"]-orig["early_MB"],gross_ms=fmean(deltas)+m["hint_ms"])
            m["break_even_count"]=m["gross_ms"]*MS/(12 if name=="all" else 11)
            batch_stats={}
            # The archived retained ledger has the full prefill cursor.
            # A tiled prompt can stop on a different descriptor phase.
            fills=dec.get("first_fills")
            for batch in (("full",) if fills else ("full","32")):
                raw=bind(pf,dec,key,batch=batch)
                turns=packet.charge(raw,pf["turns"][batch][donor],
                                    admission["results"][reader][donor][batch]["dual"]["turns"])
                if fills:
                    m.update(charge_fills(turns,pf["turns"][batch][donor],fills))
                totals=packet.totals(turns,grade)
                if abs(m["step_ms"]-totals["step_ms"])>.00001:
                    raise ValueError("steps missing from turn")
                m[batch+"_mean_s"]=totals["suite_s"]/len(turns)
                m[batch+"_first_s"]=fmean(t["prefill_ms"] for t in turns)/1000
                for judge,v in totals["seconds_per_complete"].items():
                    m[batch+"_"+judge+"_s_per_full"]=v
                batch_stats[batch]=dict(suite_s=totals["suite_s"],turns=turns)
            if name=="fixed":
                baseline=batch_stats["full"]["turns"]
            else:
                before={t["id"]:t for t in baseline}
                m["faster_turns"]=sum(t["turn_ms"]<before[t["id"]]["turn_ms"] for t in batch_stats["full"]["turns"])
                m["saved_s_per_turn"]=fmean((before[t["id"]]["turn_ms"]-t["turn_ms"])/1000
                                               for t in batch_stats["full"]["turns"])
            if donor==DONORS[0] and name in emit:
                t=export(dec,key)
                t.update(arm=key+"/"+name,policy=name,forecast_source=data.get("forecast_source","fp32"))
                if "row_checkpoint" in dec:
                    t["row_checkpoint"]=dec["row_checkpoint"]
                    t["coverage_note"]+=" Row 32 statuses use modeled wire timing and measured callback costs."
                if "service_order" in dec:
                    t["service_order"]=dec["service_order"]
                    t["coverage_note"]+=" Jobs use service rank. Direct logical outputs combine in rank order 0123. Lookup and plane fees grouped before demand."
                if any("down input quantization" in label for _,_,_,label in t["spans"]):
                    t["coverage_note"]+=" Down conversion follows each gate. Preparation has no CPU/SP split."
                t["coverage_note"]+=" Actual post router uses cold paired FP32 panels. Early hints affect only reads."
                if any("W8 issue through clear" in label for _,_,_,label in t["spans"]):
                    t["coverage_note"]+=(" PI ownership during W8 spans issue through clear. Transfer completion is "
                                         "bounded by the first idle status. Mixed calls use the measured joint wall.")
                elif any("W8 prefetch only" in label for _,_,_,label in t["spans"]):
                    t["coverage_note"]+=(" W8 hint stages use the two central physical calls by wall time. "
                                         "Mixed SP and CPU intervals stay on the consumer lane.")
                (folder/f"trace-{reader}-{name}.json").write_text(json.dumps(t,separators=(",",":"),allow_nan=False)+"\n")
            cases[name]=dict(summary=m,requests=batch_stats,waits=packet.wait_split(arm["trace"]))
            if fills:
                cases[name]["first_fills"]=fills
                m["fill_and_decode_MB"]=m["fill_MB"]+m["sd_MB"]*m["positions"]/len(fills)
            metrics.update({f"{reader}_{donor}_{name}_{k}":v for k,v in m.items()})
        for previous in dict.fromkeys(("fixed",*against)):
            before=cases[previous]["requests"]["full"]["turns"]
            for name,case in cases.items():
                if name==previous or name=="fixed":
                    continue
                report=contrast(before,case["requests"]["full"]["turns"],judgments)
                case.setdefault("contrasts",{})[previous]=report
                metrics.update({f"{reader}_{donor}_{name}_vs_{previous}_{k}":v
                                for k,v in report["summary"].items()})
        results[donor]=cases
    return dict(reader=reader,grade=grade,hint_count=data["cost"],forecast=data.get("forecast_source"),
                prompt_value=pf.get("prompt_value"),decode_value=reference.get("decode_value"),
                post=pf["projection"].get("post_route"),results=results,metrics=metrics)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--prompts",type=Path)
    ap.add_argument("--body-prompt",type=Path,help="ordered FP32 V prefill ledger")
    ap.add_argument("--trace",nargs="*",default=())
    ap.add_argument("--against",nargs="+",default=(),help="additional matched predecessor policies")
    ap.add_argument("--controls",type=Path,help="Join saved host grades only after policies finish")
    ap.add_argument("--readers",nargs="+",default=["a12","body"])
    args=ap.parse_args()
    controls=read(args.controls)["models"] if args.controls else None
    arms={}
    metrics={}
    for reader in args.readers:
        result=evaluate(args.root.resolve(),args.folder,reader,prompt_dir=args.prompts,emit=args.trace,
                        body_prompt=args.body_prompt,against=args.against,
                        judgments=controls["v6-"+reader]["cases"] if controls else None)
        metrics.update(result.pop("metrics"))
        arms[reader]=result
        for name,d in result["results"][DONORS[0]].items():
            s=d["summary"]
            print(reader,name,*(round(s[k],4) for k in
                 ("step_ms","saved_ms","early_added_MB","demand_saved_MB","sd_saved_MB",
                  "early_wait_ms","idle_ms","exposed_ms","full_mean_s")))
    path=args.folder/"score.json"
    path.write_text(json.dumps(dict(evidence="SIM-CONDITIONAL",arms=arms,metrics=metrics),
                               separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.74
