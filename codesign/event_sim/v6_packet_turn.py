"""Join free V8 reader tapes to prefill, matched retention and subsequent decode.

Run from the repo using python -m codesign.event_sim.v6_packet_turn LIMITS.
Every requested turn is in the numerator, including stops, caps and omissions.
The model comparison is an observed host-quality sensitivity only.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from .v6_resource_score import MS, bind, read, service, summarize
from .v6_resource_trace import export
from .v6_runtime_memory import value_phase

ARMS={"body":("long","t","projection"),"value":("rsp","rsp","value"),
      "a12":("a12","a12","a12")}
DONORS=("resident1","resident6")
JUDGES=("data","engram")
GRADE_FIELDS=("n","complete","partial","other","unsupported","capped","empty")


def judged(path,reader):
    """Read frozen per-reader grades. A count of unsupported can overlap other scores."""
    key="v6_"+reader+".treatment."
    values=read(path/"tracking-metrics.json")
    return dict(source=(path/"tracking-run.txt").read_text().strip(),
                counts={s:values[key+"counts."+s] for s in ("prompt","generated","reasoning","endings.cap")},
                judges={j:{s:values[key+j+"."+s] for s in GRADE_FIELDS} for j in JUDGES})


def charge(turns,prompts,admission):
    if len(turns)!=64 or set(admission)!={x["id"] for x in turns}:
        raise ValueError("missing per-request prefill calibration")
    for t in turns:
        name=t["id"]
        record=prompts[name]["staged"]
        c=record["counters"]
        a=admission[name]
        if (a["prefill_jobs"]!=c["sd_jobs"] or a["prefill_bytes"]!=c["sd_bytes"]
                or a["prefill_pi_bytes"]!=c["sd_bytes"]
                or a["unseeded_weight_bytes_saved"]!=c.get("pair_weight_bytes_saved",0)
                or a["prefill"]!=a["retained_expert"]-a["unseeded_expert"]):
            raise ValueError("preload differs from replay at "+name)
        delta=a["prefill"]/MS
        t.update(admission_ms=delta,prefill_ms=t["prefill_ms"]+delta,turn_ms=t["turn_ms"]+delta)
    return turns


def totals(turns,grade):
    if len(turns)!=64 or len({r["id"] for r in turns})!=64:
        raise ValueError("matched set must span every request")
    counts=grade["counts"]
    if (sum(t["prompt"] for t in turns)!=counts["prompt"] or
            sum(t["generated"] for t in turns)!=counts["generated"] or
            sum(t["steps"] for t in turns)!=counts["generated"]-64 or
            sum(t["reason"]=="cap" for t in turns)!=counts["endings.cap"]):
        raise ValueError("saved lengths differ from the scored cohort")
    seconds=sum(t["turn_ms"] for t in turns)/1000
    price={}
    for j,record in grade["judges"].items():
        if record["n"]!=64 or record["capped"]!=counts["endings.cap"]:
            raise ValueError("missing outputs in grade panel")
        price[j]=seconds/record["complete"] if record["complete"] else None
    return dict(suite_s=seconds,seconds_per_complete=price,
                step_ms=sum(t["decode_ms"] for t in turns)/sum(t["steps"] for t in turns),
                mean_admission_ms=fmean(t["admission_ms"] for t in turns),
                summary=summarize(turns))


def wait_split(trace):
    totals=Counter()
    for wait in trace["waits"]:
        if wait["end"]<=wait["start"] or wait["end"]>wait["release"]:
            raise ValueError("broken blocker interval")
        totals[wait["cause"]]+=wait["end"]-wait["start"]
    return {k:v/MS for k,v in totals.items()}


def replay(root,reader,*,variant="dual",directory=None,write_trace=True):
    tag,impl,grade_id=ARMS[reader]
    folder=directory or root/"decode"/"packet"
    path=root/"prefill"/"retain"/"packet"/"dual"
    if reader=="a12":
        path=path/"a12"
    price=read(path/"price.json")
    grade=judged(root.parents[4]/"broad64-20261227"/("v8-"+grade_id),reader)
    suffix="" if variant=="dual" else "-"+variant
    pf=read(folder/("prefill-"+tag+suffix+".json.gz"))
    dec=read(folder/("decode-"+tag+".json.gz"))
    if (pf["bank"]!="d" or pf["signed_bank"]!="d" or not pf["advance"] or not pf["last_only"]
            or dec["reader"]!=reader or dec["projection"]["value"]!=impl
            or not dec["projection"]["long_first"] or
            price["cohort"]!=[x["id"] for x in dec["lengths"]]):
        raise ValueError("wrong prefill, projection, or tape")
    if grade["counts"]["reasoning"]!=sum(r["reasoning"] for r in dec["lengths"]):
        raise ValueError("wrong reasoning tape")
    outcomes={}
    for d in DONORS:
        key="retain38/"+d+"/signed-d"
        arm=dec["results"][key]
        facts=dict(service=service(arm),policies=arm["policies_ms"],wall=arm["wall_ms"],
                   b01_waits=wait_split(arm["trace"]),b01_step_ms=arm["trace"]["ms"])
        if d==DONORS[0] and write_trace:
            trace=export(dec,key)
            trace["coverage_note"]+=" Larger fragment first, 38 retained pages, D prefix at 888 sectors. This is one witness."
            (folder/("trace-"+reader+".json")).write_text(json.dumps(
                trace,allow_nan=False,separators=(",",":"))+"\n")
        for batch in ("full","32"):
            raw=bind(pf,dec,key,batch=batch)
            prompts=pf["turns"][batch][d]
            turns=charge(raw,prompts,price["results"][reader][d][batch][variant]["turns"])
            if abs(arm["policies_ms"]["hybrid"]-totals(turns,grade)["step_ms"])>1e-4:
                raise ValueError("turn ledger disagrees with decode wall")
            facts[batch]=dict(**totals(turns,grade),turns=turns)
        outcomes[d]=facts
    if reader!="body":
        for mem in pf["memory"].values():
            mem["value"]=value_phase(mem)
    return dict(grade=grade,reader=reader,variant=variant,projection=dec["projection"],
                memory=pf["memory"],outcomes=outcomes)


def compare(root):
    arms={r:replay(root,r) for r in ARMS}
    variants={}
    for r,pol in (("body","serial"),("body","reuse"),("a12","reuse")):
        variants[r+"_"+pol]=replay(root,r,variant=pol,write_trace=False)
    metrics={}
    for r,arm in {**arms,**variants}.items():
        for d,x in arm["outcomes"].items():
            base=f"{r}_{d}_"
            metrics[base+"step_ms"]=x["full"]["step_ms"]
            for k in ("pi_bytes","sd_bytes","pi_ideal_ms","sd_ideal_ms"):
                metrics[base+k]=x["service"][k]
            for k in ("one","third","fourth","in_order","ordinary","blocking"):
                metrics[base+k+"_extra_ms"]=x["policies"][k]-x["policies"]["hybrid"]
            for batch in ("full","32"):
                x0=x[batch]
                prefix=base+batch+"_"
                metrics[prefix+"suite_s"]=x0["suite_s"]
                metrics[prefix+"admission_ms"]=x0["mean_admission_ms"]
                for k in ("turn_ms","decode_ms","prefill_ms"):
                    metrics[prefix+k]=x0["summary"][k]["mean_ms"]
                for j,v in x0["seconds_per_complete"].items():
                    metrics[prefix+j+"_seconds_per_complete"]=v
        for j,row in arm["grade"]["judges"].items():
            metrics.update({r+"_"+j+"_"+k:v for k,v in row.items()})
        metrics.update({r+"_"+k:v for k,v in arm["grade"]["counts"].items()})
    return dict(evidence="SIM-CONDITIONAL",context=128,weight_mix="V6 Think V8 affine Q4_K_M + 12 Q8_0 V, FP16 KV",
                reference="body",arms=arms,sensitivities=variants,metrics=metrics,
                limits=["Warm mapped, resets lazy admission at every prompt. Full-credit and error grades are from saved host readers.",
                        "First prediction and one retention admission included in prefill. All stop and capped decisions count.",
                        "Fully batched and 32-row prompt alternatives use the same decoded tape. Tied head is a projected physical stream.",
                        "Q4, Q6 and V SP working sets are exclusive. Slot trials need an executable runtime.",
                        "Wait detail is b01 step 1 only. The sustained byte rates are conditional service bounds."])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    result=compare(args.root.resolve())
    (args.root/"decode"/"packet"/"score.json").write_text(json.dumps(
        result,separators=(",",":"),allow_nan=False)+"\n")
    for name,arm in {**result["arms"],**result["sensitivities"]}.items():
        x=arm["outcomes"][DONORS[0]]
        print(name,round(x["full"]["step_ms"],3),*[tuple(round(t,3) for t in
              (x[b]["summary"]["prefill_ms"]["mean_ms"]/1000,x[b]["suite_s"]/64,
               *x[b]["seconds_per_complete"].values())) for b in ("full","32")])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
