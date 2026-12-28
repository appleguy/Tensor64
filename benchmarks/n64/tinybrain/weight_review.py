"""Review any new weight_pair --sweep output without showing arm names to the reviewer."""
import argparse
import json
from pathlib import Path
import random
import re
from collections import Counter


def paired_pvalue(deltas):
    """Exact two-sided sign flips, treating both forms of each item as one unit."""
    counts=Counter({0:1})
    for d in deltas:
        if d:
            next_counts=Counter()
            for x,n in counts.items():
                next_counts[x+d]+=n
                next_counts[x-d]+=n
            counts=next_counts
    return sum(n for x,n in counts.items() if abs(x)>=abs(sum(deltas)))/sum(counts.values())


def final(arm):
    text = arm["text"].rsplit("</think>", 1)[-1].strip()
    return text if "<think>" not in text else ""


def blinded(rows,known=None):
    rng = random.Random(128717)
    for k,row in rows.items():
        versions = {}
        for model,arm in row["arms"].items():
            versions.setdefault((arm["stop"],final(arm)),[]).append(model)
        answers = [v for v in versions.items() if not known or (k,*v[0]) not in known]
        rng.shuffle(answers)
        for slot, ((stop,text),names) in enumerate(answers):
            yield k,chr(65+slot),stop,text,names


def labels(rows,grades,old=None):
    lookup={}
    valid=set()
    for k,slot,stop,text,_ in blinded(rows,old):
        valid.add((k,slot))
        lookup[k,stop,text]=bool(stop and text and slot in grades[k])
    assert grades.keys()=={k for k,_ in valid}
    assert all((k,s) in valid for k,v in grades.items() for s in v)
    return lookup


def score(rows, gold, grades,known=None):
    # A single judgment for identical responses with the same termination status.
    judgments = {}
    if grades is not None:
        lookup={**(known or {}),**labels(rows,grades,known)}
        for k,slot,stop,text,names in blinded(rows):
            for model in names:
                judgments[k,model] = lookup[k,stop,text]
    metrics={"prompts":len(rows),"steps":sum(len(r["arms"]["Q8"]["ids"]) for r in rows.values())}
    for model in next(iter(rows.values()))["arms"]:
        a={k:r["arms"][model] for k,r in rows.items()}
        def hits(k):
            return bool(a[k]["stop"] and re.search(r"(?<!\w)"+re.escape(gold[k].casefold())+r"(?!\w)",
                        final(a[k]).casefold()))
        prefix=model.lower()+"_"
        metrics[prefix+"stops"]=sum(arm["stop"] for arm in a.values())
        metrics[prefix+"final"]=sum(bool(arm["stop"] and final(arm)) for arm in a.values())
        metrics[prefix+"changed"]=sum(len(arm["changed"]) for arm in a.values())
        metrics[prefix+"kl"]=sum(arm["kl_sum"] for arm in a.values())/metrics["steps"]
        for ref in ("F16","Q8"):
            if ref not in next(iter(rows.values()))["arms"]: continue
            metrics[prefix+"same_"+ref.lower()]=sum(a[k]["ids"]==rows[k]["arms"][ref]["ids"] for k in a)
            metrics[prefix+"diff_"+ref.lower()]=sum(
                x!=y for k in a for x,y in zip(a[k]["forced"],rows[k]["arms"][ref]["forced"],strict=True))
        for fam in (("E","F") if all(gold.values()) else ()):
            keys=[k[:-1] for k in a if k.startswith(fam) and k.endswith("a")]
            assert keys and all(k+"b" in a for k in keys)
            for kind in ("literal","useful"):
                if kind=="useful" and not judgments: continue
                good=hits if kind=="literal" else lambda k: judgments[k,model]
                group=prefix+fam.lower()+"_"+kind+"_"
                for tag in ("a","b","ab"):
                    metrics[group+tag]=sum(all(good(k+s) for s in tag) for k in keys)
        if judgments:
            metrics[prefix+"useful"]=sum(judgments[k,model] for k in a)
            metrics[prefix+"gains"]=sum(judgments[k,model] and not judgments[k,"Q8"] for k in a)
            metrics[prefix+"losses"]=sum(not judgments[k,model] and judgments[k,"Q8"] for k in a)
            deltas=Counter()
            for k in a:
                deltas[k[:-1] if all(gold.values()) else k]+=judgments[k,model]-judgments[k,"Q8"]
            metrics[prefix+"paired_p"]=paired_pvalue(deltas.values())
    return metrics


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--blind",action="store_true")
    parser.add_argument("--existing",type=Path,help="previously scored folder for reusing identical replies")
    parser.add_argument("--reuse",type=Path,action="append",default=[],help="reuse further reviews in order")
    parser.add_argument("--grades",type=Path,help="JSON key to string of acceptable letters or empty")
    args=parser.parse_args()
    rows=json.loads((args.directory/"sweep.json").read_text())["rows"]
    original=args.existing or args.directory
    panel={k:(q,g) for k,q,g in (line.split("\t",2) for line in
            (original/"panel.tsv").read_text().splitlines())}
    assert rows.keys()==panel.keys() and all(panel[k][0]==r["question"] for k,r in rows.items())
    known=None
    if args.existing:
        prior=json.loads((original/"sweep.json").read_text())["rows"]
        assert all(r["prompt"]==prior[k]["prompt"] and r["arms"]["Q8"]["ids"]==
                   prior[k]["arms"]["Q8"]["ids"] for k,r in rows.items())
        known=labels(prior,json.loads((original/"grades.json").read_text()))
        for folder in args.reuse:
            previous=json.loads((folder/"sweep.json").read_text())["rows"]
            assert all(r["prompt"]==previous[k]["prompt"] for k,r in rows.items())
            known.update(labels(previous,json.loads((folder/"grades.json").read_text()),known))
    if args.blind:
        for k,slot,stop,text,_ in blinded(rows,known):
            if slot=="A": print(k,*panel[k],sep="\t")
            print(slot,"stop" if stop else "limit",json.dumps(text,ensure_ascii=False),sep="\t")
    else:
        grades=json.loads(args.grades.read_text()) if args.grades else None
        print(json.dumps(score(rows,{k:g for k,(_,g) in panel.items()},grades,known),indent=2))
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21.4
