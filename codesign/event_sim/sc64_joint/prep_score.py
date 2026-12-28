"""Score activation readiness using only completed status reads and real ordered PI."""
import argparse
import json
from pathlib import Path

from .ledger_score import ERRORS, load
from .prep import POLICIES, check
from .prep_probe import bound, cases, locate, read_cost


def analyze(layer, marks, data, count):
    result = []
    for mark in marks:
        rank,a,z = mark
        j,issue,before = locate(layer,mark)
        sample, = [r for r in data["reads"] if r["action"]==j and r["kind"]==1]
        first, = [p for p in data["pi"] if p["action"]==issue]
        size,need = first["size"],first["need"]
        sd = data["sd"][need-1]
        start = sample["end"]+before
        end = start+z-a
        joined = issue < j
        checked = bool(count and not joined)
        prior = max((r["seen"] for r in data["reads"] if r["end"]<=sample["start"]),default=0)
        ack = max((p["ack"] for p in data["pi"] if p["rank"]==rank and p["joined"]<=start),default=0)
        check(size in (18944,26880) and first["ack"]==888*512+size and
              first["rank"]==rank and need>0 and sd["posted"]<=sample["start"] and
              ack==(first["ack"] if joined else 888*512), "wrong first-down ownership")
        seen = sample["seen"]>=need
        check(seen == (sd["visible"]<=start) and
              (not checked or (prior<need and not before)), "stale or redundant gate read")
        if joined:
            nxt, = [p for p in data["pi"] if p["action"]==j+1]
            check(seen and first["joined"]<=start<end<=nxt["issue"],"overlap after join")
            waits = 0
        else:
            idle, = [g for g in data["idle"] if g["action"]==j+1]
            waits = idle["iterations"]
            check(idle["start"]==sample["end"] and end<=idle["start"]+idle["required"] and
                  idle["end"]<=first["issue"] and bool(waits)!=seen,
                  "invalid activation wait")
        result.append(dict(layer=layer.number,rank=rank,size=size,need=need,ack=ack,
            previous=prior,seen=sample["seen"],last_read=sample["start"],last_end=sample["end"],
            start=start,end=end,posted=sd["posted"],head=sd["head"],visible=sd["visible"],
            head_gap=sd["head"]-start,seen_gap=sd["visible"]-start,
            issue=first["issue"],wire=first["end"]-first["launch"],joined=first["joined"],
            prejoined=joined,checked=checked,waits=waits,ready=seen))
    check(sum(x["checked"] for x in result)==count,"wrong conditional sample count")
    return result


def totals(raw, rows):
    pending = [x for x in rows if not x["prejoined"]]
    def amounts(xs):
        return dict(pieces=len(xs),q4=sum(x["size"]==18944 for x in xs),
                    q6=sum(x["size"]==26880 for x in xs),bytes=sum(x["size"] for x in xs))
    out = {}
    for key,subset in (("prejoined",[x for x in rows if x["prejoined"]]),
                       ("pending",pending),
                       ("eligible",[x for x in pending if x["ready"]]),
                       ("unseen",[x for x in pending if not x["ready"] and x["head_gap"]<=0]),
                       ("late",[x for x in pending if x["head_gap"]>0])):
        out.update({key+"_"+k:v for k,v in amounts(subset).items()})
    out.update(checks=sum(x["checked"] for x in pending),
               prep_wait_polls=sum(x["waits"] for x in pending),
               late_at_end=sum(x["head"]>x["end"] for x in pending),
               visible_at_end=sum(x["visible"]<=x["end"] for x in pending),
               eligible_overlap_limit=sum(min(x["end"]-x["start"],x["wire"])
                                           for x in pending if x["ready"]),
               wire=sum(x["wire"] for x in pending))
    for key in ("polls","joined","head","visible","sd_bytes","requests","jobs","wrap",
                "posts","words","visits","stops","joins",*ERRORS):
        out[key]=sum(d["end"][key] for d in raw)
    out["pi_bytes"]=2*out["words"]
    out["minimum"]=min(d["end"]["minimum"] for d in raw)
    return out


def score(root,build,control):
    raw, layers, metrics = {},{},{}
    policy_rows = {tag:[] for tag in POLICIES}
    for policy,i,layer,marks,n in cases(root,control is not None):
        key = f"{policy}_{i:02}"
        data = raw[key] = load(*bound(build,policy,layer,n))
        rows = analyze(layer,marks,data,n)
        policy_rows[policy].extend(rows)
        end = data["end"]
        entry = layers[key] = dict(rows=rows,joined=end["joined"],polls=end["polls"])
        if control is not None:
            ref = control[key]
            if not n:
                check(data==ref,"changed no-op layer")
            for r,other in (("pi",("rank","cart","size","source","ack","need")),
                            ("sd",("lba","cart","sectors","slot")),
                            ("posts",("tail","first"))):
                check(all(all(a[k]==b[k] for k in other) for a,b in
                          zip(data[r],ref[r],strict=True)),"different transfer sequence")
            entry["saved"] = ref["end"]["joined"]-end["joined"]
            entry["poll_delta"] = end["polls"]-ref["end"]["polls"]
    summary = {}
    for tag,rows in policy_rows.items():
        check(len(rows)==48,"missing prep")
        entries = [v for k,v in layers.items() if k.startswith(tag+"_")]
        total = summary[tag] = totals([d for k,d in raw.items() if k.startswith(tag+"_")],rows)
        if control is not None:
            total.update(saved=sum(e["saved"] for e in entries),
                         poll_delta=sum(e["poll_delta"] for e in entries),
                         changed_layers=sum(bool(e["saved"]) for e in entries))
            total["entry_ticks"],total["read_ticks"] = read_cost()
        metrics.update({tag+"_"+k:v for k,v in total.items()})
    metrics.update(layers=len(layers),new_cases=sum(any(x["checked"] for x in l["rows"])
                   for l in layers.values()) if control is not None else len(layers))
    return dict(observed=raw),dict(metrics=metrics,totals=summary,layers=layers)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--control",type=Path)
    args = parser.parse_args()
    ref = json.loads(args.control.read_text())["observed"] if args.control else None
    raw,summary = score(args.root.resolve(),args.build.resolve(),ref)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
