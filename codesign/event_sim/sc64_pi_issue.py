"""Measure the marginal cost of issue27 host choices, with an equal ALU budget.

The table lookup is paired with its exact address. A second issue over
disjoint owners is paired with a direct one-piece request of the same size.
The useful-work window covers the same eight blocks in each arm. There are
no inner timestamps in this fixture, so no PI service duration is inferred.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from .sc64_joint_service import MHZ, summary

SPLITS = (14336,1024,14848,1536)
WIDTH = 27648
REPS = 16
DIGEST = 0xf08404f9


def aggregate(rows, field):
    """Retain tails and paired signs. Use each pass/shape once as a cluster."""
    per_case=[r[field] for r in rows]
    values=[x for row in per_case for x in row]
    centers=[median(row) for row in per_case]
    return dict(all=summary(values),medians=centers,center=median(centers),
                warm=summary([x for row in per_case for x in row[1:]]),
                first=summary([row[0] for row in per_case]),
                positive=sum(x>0 for x in values),negative=sum(x<0 for x in values),
                equal=values.count(0))


def subtract(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def score(receipt):
    if (receipt["mode"]!="image_c" or not receipt["timing_usable"] or receipt["skipped"]
            or len(receipt["cases"])!=60 or receipt["view"]["width"]!=320):
        raise ValueError("need a complete physical Image C 320-wide capture")
    observed={}
    words=transfers=0
    for c in receipt["cases"]:
        a=c["arm"]
        idx=(a["pass"],a["shape"],a["arm"])
        if (idx in observed or not c["check"]["ok"] or not c["profile"]["ok"]
                or any(c["check"][k] for k in ("bad","before","after"))
                or len(c["samples"])!=REPS):
            raise ValueError("incompatible or incomplete case")
        vals=[]
        for rep,s in enumerate(c["samples"]):
            if (s["id"]!=a["id"] or s["rep"]!=rep or not s["ok"] or s["digest"]!=DIGEST
                    or (s["hi"]-s["lo"])%2**32!=s["count"] or not 0<s["count"]<2**31):
                raise ValueError("wrong sample, work or timing")
            vals.append(s["count"])
        if a["bytes0"]+a["bytes1"]!=(WIDTH if a["arm"]!="alu" else 0):
            raise ValueError("unequal work")
        observed[idx]=a,vals
        words+=c["check"]["words"]
        transfers+=REPS*(int(a["bytes0"]>0)+int(a["bytes1"]>0))
    if (transfers,words)!=(1408,6193152):
        raise ValueError("missing PI operations or word checks")
    alu,whole,two=[],[],[]
    for run in range(4):
        _,cpu=observed[run,0,"alu"]
        alu.append(dict(run=run,count=cpu))
        whole_ref,control=observed[run,1,"direct"]
        for shape in (1,2,3):
            a,d=observed[run,shape,"direct"]
            b,t=observed[run,shape,"table"]
            if (any(a[k]!=b[k] for k in ("slot","cart0","cart1","dram","first","bytes0","bytes1"))
                    or a["first"]!=8 or a["bytes1"]):
                raise ValueError("lookup comparison changed the transfer")
            whole.append(dict(run=run,shape=shape,slot=a["slot"],cart=a["cart0"],dram=a["dram"],
                              direct=d,table=t,lookup=subtract(t,d),issue=subtract(d,cpu)))
        for shape,left in enumerate(SPLITS,4):
            a,i=observed[run,shape,"inline"]
            b,s=observed[run,shape,"sync"]
            if (any(a[k]!=b[k] for k in ("cart0","cart1","dram","bytes0","bytes1"))
                    or a["cart0"]!=whole_ref["cart0"] or a["dram"]!=whole_ref["dram"]
                    or a["bytes0"]!=left or b["first"]!=8
                    or a["first"]!=max(1,min(7,(8*left+WIDTH//2)//WIDTH))):
                raise ValueError("wrong owner split or work budget")
            two.append(dict(run=run,shape=shape,left=left,first=a["first"],inline=i,sync=s,
                            second=subtract(i,control),saved=subtract(s,i)))
    def totals(rows,names):
        return {name:aggregate(rows,name) for name in names.split()}
    first="direct table lookup issue"
    second="inline sync second saved"
    single=totals(whole,first)
    double=totals(two,second)
    by_piece={str(x):totals([r for r in two if r["left"]==x],second) for x in SPLITS}
    paired={str(x):totals([r for r in whole if r["shape"]==x],first) for x in (1,2,3)}
    # The low/high across pass medians are scenario inputs, not confidence limits.
    def curve(sample):
        lo,mid,hi=min(sample["medians"]),sample["center"],max(sample["medians"])
        return dict(low=lo,center=mid,high=hi)
    prices=dict(lookup=curve(single["lookup"]),second={k:curve(v["second"]) for k,v in by_piece.items()})
    result=dict(units="VR4300 Count for eight ALU blocks. Equal ordinals within a pass.",
                control=aggregate(alu,"count"),whole=single,two=double,by_shape=paired,
                by_left=by_piece,price=prices,rows=dict(alu=alu,whole=whole,two=two),
                view=receipt["view"],words=words,starts=transfers,
                limits="Hot LUT, two addresses per shape, 320-wide VI, no SD or expert kernel; "
                       "second includes the branch, different source and extra join. No wire estimate.")
    metrics=dict(samples=60*REPS,starts=transfers,words=words,
                 alu_count=result["control"]["center"],direct_count=single["direct"]["center"],
                 issue_delta_count=single["issue"]["center"],lookup_delta_count=single["lookup"]["center"],
                 lookup_ns=1000*single["lookup"]["center"]/MHZ,
                 inline_count=double["inline"]["center"],extra_issue_count=double["second"]["center"],
                 inline_wins=double["saved"]["positive"],inline_pairs=double["saved"]["all"]["n"])
    metrics.update({f"inline_saved_{k}_count":v["saved"]["center"] for k,v in by_piece.items()})
    return result,metrics


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    root=parser.parse_args().directory
    output,metrics=score(json.loads((root/"comparison.json").read_bytes()))
    for name,record in (("score.json",output),("tracking-metrics.json",metrics)):
        (root/name).write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.44
