"""Join a V6 prompt schedule, exact route ledger and measured components once.

python -m codesign.event_sim.v6_resource_score DIRECTORY. The live clock starts
with warm mapped weights and empty per-request lazy state. Input and output
tapes are not included in the report.
"""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median

from .v6_resource_trace import validate

MS=46875
LAYERS=12


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix==".gz" else raw)


def distribution(rows):
    if not rows:
        return None
    return dict(n=len(rows),mean_ms=fmean(rows),median_ms=median(rows),
                p90_ms=sorted(rows)[ceil(len(rows)*.9)-1],min_ms=min(rows),max_ms=max(rows))


def bind(prefill,decode,key,*,batch="32",policy="staged",deltas=None):
    """Combine wall, never a sum of device busy intervals."""
    layout,donor,bank=key.split("/")
    arm=decode["results"][key]
    prompts=prefill["turns"][batch][donor]
    lengths=decode["lengths"]
    names=[v["id"] for v in lengths]
    if (prefill.get("reader","pc") != decode.get("reader","pc")
            or prefill.get("projection")!=decode.get("projection")
            or prefill.get("signed_rom")!=decode.get("signed_rom")
            or len(names)!=64 or len(set(names))!=64 or set(prompts)!=set(names)
            or prefill["stream_rom"]!=decode["stream_rom"] or not prefill["head"]
            or prefill["head"]["count"]!=arm["heads"]["104"]["count"]
            or not prefill["memory"][batch]["fits"]):
        raise ValueError("coverage, head, or clock mismatch")
    early=None
    if deltas:
        if (layout,bank)!=("stable213","single") or len(deltas[donor])!=LAYERS*len(arm["rows"]):
            raise ValueError("no paired last-rank replay for this arm")
        early=deltas[donor]
    turns=[]
    offset=0
    for item in lengths:
        name=item["id"]
        p,r=item["prompt"],item["generated"]
        if min(p,r)<1 or p+r>128:
            raise ValueError("invalid live length")
        prompt=prompts[name][policy]
        if (prompt["rows"]!=p or prompt["readout_index"]!=p-1
                or prompt["count"]!=sum(prompt["wall"].values())
                or prompt["readout_count"]!=prefill["head"]["count"]):
            raise ValueError("unmatched predicted ID zero")
        wall=debit=0
        for step in range(1,r):
            row=arm["rows"][offset]
            if row[:3]!=[name,step,p+step] or row[3]<=0:
                raise ValueError("missing, reordered, or unmatched decode position")
            wall+=row[3]
            if early is not None:
                debit+=sum(early[offset*LAYERS:(offset+1)*LAYERS])
            offset+=1
        cost=prompt["count"]+wall
        turns.append(dict(id=name,prompt=p,generated=r,steps=r-1,reason=item["reason"],
                          prefill_ms=prompt["count"]/MS,decode_ms=wall/MS,turn_ms=cost/MS,
                          recut_ms=(cost+debit)/MS if early is not None else None))
    if offset!=len(arm["rows"]) or abs(sum(x["decode_ms"] for x in turns)-offset*sum(arm["wall_ms"].values()))>1e-4:
        raise ValueError("decode does not conserve wall")
    return turns


def summarize(turns):
    keys=["prefill_ms","decode_ms","turn_ms"]
    if all(x["recut_ms"] is not None for x in turns):
        keys.append("recut_ms")
    fields={k:distribution([row[k] for row in turns]) for k in keys}
    fields["by_length"]={str(n):distribution([v["turn_ms"] for v in turns if v["generated"]<=n])
                         for n in (8,16,32,64)}
    fields["by_stop"]={reason:distribution([v["turn_ms"] for v in turns if v["reason"]==reason])
                       for reason in sorted(set(x["reason"] for x in turns))}
    return fields


def service(arm):
    """Resource floors conditional on fixed bytes and specified sustained rates."""
    means=arm["means"]
    pi=means.get("body_bytes",11796480)+5040+means["pi_bytes"]+arm["heads"]["104"]["stats"]["pi_bytes"]
    sd=512*(means["demand_sectors"]+means["early_sectors"])
    result=dict(pi_bytes=pi,sd_bytes=sd)
    for name,b,rate in (("pi",pi,51.10),("sd",sd,23.11)):
        result[name+"_rate_MB_s"]=rate
        result[name+"_ideal_ms"]=b/(1000*rate)
    result["ideal_parallel_ms"]=max(result["pi_ideal_ms"],result["sd_ideal_ms"])
    result["ideal_with_separate_head_ms"]=max(result["sd_ideal_ms"],(pi-20160000)/51100)+arm["wall_ms"]["readout"]
    result["status"]="Conditional service demand at fixed bytes. Sustained reference rates are not hardware upper bounds."
    return result


def challenge(prefills,donor):
    tests=(("query","legacy","ref"),("bank","ref","2bank"),("last_join","ref","adv"),
           ("last_join_dual","2bank","ad2bank"),("first_down","ref","current"),
           ("first_down_dual","2bank","dual"))
    comparison={}
    for name,left,right in tests:
        by={}
        for batch in ("32","full"):
            a,b=[prefills[x]["turns"][batch][donor] for x in (left,right)]
            rows=[]
            for key in a:
                u,v=a[key]["staged"],b[key]["staged"]
                if name!="query":
                    for field in ("sd_jobs","sd_bytes","pi_reads","pi_bytes","pi_wire","sd_dat"):
                        if u["counters"][field]!=v["counters"][field]:
                            raise ValueError(f"unaligned {name} {field}")
                rows.append((u["count"]-v["count"])/MS)
            by[batch]=dict(distribution(rows),wins=sum(x>0 for x in rows),losses=sum(x<0 for x in rows))
        comparison[name]=by
    return comparison


def score(root):
    panels={s:read(root/"prefill"/(s+".json.gz")) for s in ("legacy","ref","adv","2bank","ad2bank","current","dual")}
    decode=read(root/"decode/current.json.gz")
    change=read(root/"visual/dependencies/optimizer/native/deltas.json.gz")["deltas"]
    metrics=dict(requests=64,inputs=sum(x["prompt"] for x in decode["lengths"]),
                 decisions=sum(x["generated"] for x in decode["lengths"]),steps=decode["metrics"]["positions"])
    if (metrics["inputs"],metrics["decisions"],metrics["steps"])!=(1771,2747,2683):
        raise ValueError("wrong reference workload")
    scenarios={}
    for label,arm in decode["results"].items():
        donor=label.split("/")[1]
        if arm["trace"]["expert_detail"]:
            validate(arm["trace"])
        variant=label.replace("/","_")
        turns=bind(panels["2bank"],decode,label,deltas=change if label==f"stable213/{donor}/single" else None)
        summary=summarize(turns)
        load=service(arm)
        scenarios[label]=dict(turns=turns,summary=summary,service=load,wall_ms=arm["wall_ms"],
                               policies_ms=arm["policies_ms"],mean_position=arm["means"])
        metrics[variant+"_mean_ms"]=summary["turn_ms"]["mean_ms"]
        metrics[variant+"_mean_position_ms"]=sum(arm["wall_ms"].values())
        if "recut_ms" in summary:
            for k in ("mean_ms","median_ms","p90_ms"):
                metrics[donor+"_turn_"+k]=summary["turn_ms"][k]
            metrics[donor+"_recut_ms"]=summary["recut_ms"]["mean_ms"]
            for name,v in load.items():
                if isinstance(v,(int,float)):
                    metrics[donor+"_"+name]=v
            for name,v in arm["policies_ms"].items():
                metrics[donor+"_"+name+"_ms"]=v
            for name,v in arm["wall_ms"].items():
                metrics[donor+"_wall_"+name+"_ms"]=v
    comparisons={}
    for donor in ("resident1","resident6"):
        comparisons[donor]=challenge(panels,donor)
        for name,rows in comparisons[donor].items():
            for batch,row in rows.items():
                metrics[f"{donor}_{name}_{batch}_saved_ms"]=row["mean_ms"]
        for label,profile in panels.items():
            for batch,line in profile["summary"].items():
                for policy,s in line[donor].items():
                    metrics[f"{donor}_{label}_{batch}_{policy}_prefill_ms"]=s["mean_ms"]
    return dict(model="V6 Think V8 Q4_K_M with Q8_0 V x12, FP16 KV, c128",
                evidence="SIM-CONDITIONAL",metrics=metrics,scenarios=scenarios,
                reference="stable213/resident1/single",
                prefill="32 rows, last-only, two Q4 SP banks, ordinary post and first down",
                contrasts=comparisons,
                limitations=decode["limitations"]+panels["2bank"]["limits"]+[
                    "Routing and lengths frozen to the Broad64 PC run including unsuccessful replies and all stops.",
                    "Signed packet coefficients and Q6 activation differences need their own free route and clocks.",
                    "Rank D is applied only to its original single bank controls with invariant terminal windows."])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    out=score(a.root)
    print(json.dumps(out,indent=2,allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
