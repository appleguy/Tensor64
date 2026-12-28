"""Reduce actual 611 seams, gate samples and last ACKs for the two A12 clocks."""
import argparse
import json
from pathlib import Path

from .activation_score import observe
from .active_cut import cases, DONORS, ISOLATED, SHAPE, CUTS
from .ledger import check, stem
from .ledger_score import ERRORS, load
from .staged_score import boundary

TAG={636:"stage611",666:"ready666",722:"ready722"}


def compare(current,ref):
    # One recut may alter the gate for band twelve. No payload or byte
    # ownership change is allowed. ACKs are sampled at the PI join.
    for field,keys in (("pi",("index","rank","size","cart","source","ack","offset")),
                       ("posts",("first","tail","ack0","ack1","ack2","ack3"))):
        check(all(all(a[k]==b[k] for k in keys)
                  for a,b in zip(current[field],ref[field],strict=True)),
              "different PI bytes or publication ownership")
    check(current["posts"][:2]==ref["posts"][:2] and
          current["idle"][0]==ref["idle"][0] and
          current["end"]["sd_bytes"]==ref["end"]["sd_bytes"] and
          current["end"]["words"]==ref["end"]["words"],"different reader or traffic")


def waiting(data,layer,native):
    """Pair demand waits, keeping the gate and idle work separate."""
    waits=[]
    for row,group in zip(data["idle"][1:],native["wait_groups"],strict=True):
        j=row["action"]
        need=layer.early+group["need"]
        start,stop=group["first_read"],group["stop_read"]
        action=layer.actions[j]
        check(action[0]==2 and action[4:6]==(need,stop-start),"changed idle group")
        planned=native["head_reads"][start:stop]
        actual=[x for x in data["reads"] if x["action"]==j and x["kind"]==2]
        sd=data["sd"][need-1]
        check(len(actual)==row["iterations"] and sd["visible"]<=row["end"],
              "unobserved demand wait exit")
        # Count margin positive when the completion was visible by the end
        # of the planned read. On the pins retain the start and return edges.
        waits.append(dict(need=need,planned=len(planned),actual=len(actual),
                      plan_ready=group["visible_by"],plan_end=planned[-1]["end"],
                      plan_margin=planned[-1]["end"]-group["visible_by"],
                      plan_prior=(planned[-2]["end"]-group["visible_by"] if len(planned)>1 else None),
                      pin_head=sd["head"],pin_poll=sd["poll"],pin_end=sd["visible"],
                      pin_launch_margin=sd["poll"]-sd["head"]))
    return waits


def result(data,layer,native,origin,gates,endpoint,ref,prior):
    compare(data,ref)
    seams=boundary(data,layer,TAG[endpoint])
    samples=observe(data,layer,native,origin,gates)
    changes=[]
    for x,y in zip(seams,prior if prior is not None else seams,strict=True):
        check(all(x[k]==y[k] for k in ("rank","base","hot","cold","ring","ordinal",
              "demand_start","last_hot_head","early_seen","high_ack","low_ack")),
              "different seam or release")
        changes.append(dict(rank=x["rank"],issue=x["high_issue"]-y["high_issue"],
                            joined=x["low_join"]-y["low_join"],
                            first=x["first_seen"]-y["first_seen"],
                            next=x["next_seen"]-y["next_seen"]))
    end=data["end"]
    check(end["joins"]==0 and end["stops"]==end["jobs"] and
          all(x["commit"]<x["head"]<=x["visible"] for x in data["sd"]),
          "not a stock retirement")
    item=dict(seams=len(seams),one=sum(x["need_one"] for x in seams),
              distinct=sum(x["first_alone"] for x in seams),
              before_second=sum(x["issued_before_second"] for x in seams),
              first_moves=sum(bool(x["issue"]) for x in changes),
              earlier=sum(x["issue"]<0 for x in changes),
              low_moves=sum(bool(x["joined"]) for x in changes),
              min_slack=min((x["signed_slack"] for x in seams),default=0),
              max_slack=max((x["signed_slack"] for x in seams),default=0),
              checks=len(gates),hits=sum(x["carried"] for x in samples),
              exact=sum(x["seen"]==x["predicted"] for x in samples if x["checked"]),
              q4=sum(x["carried"] and x["size"]==18944 for x in samples),
              q6=sum(x["carried"] and x["size"]==26880 for x in samples),
              prejoined=sum(x["prejoined"] for x in samples),
              joined=end["joined"]-data["posts"][0]["end"],
              saved=ref["end"]["joined"]-end["joined"],
              head_delta=end["head"]-ref["end"]["head"],
              observed_delta=end["visible"]-ref["end"]["visible"],
              floor=end["minimum"],early_polls=data["idle"][0]["iterations"],
              pi_bytes=2*end["words"],planned=native["count"])
    for key in ("jobs","requests","posts","stops","wrap","visits","sd_bytes","polls",
                "catchup","active_pi"):
        item[key]=end[key]
    waits=waiting(data,layer,native)
    item.update(planned_idle=sum(w["planned"] for w in waits),
                observed_idle=sum(w["actual"] for w in waits))
    return dict(metrics=item,seams=seams,changes=changes,waits=waits,
                samples=[x for x in samples if x["checked"]])


def summary(entries):
    items=[x["metrics"] for x in entries]
    total={k:sum(x[k] for x in items) for k in items[0]}
    total.update(floor=min(x["floor"] for x in items),
                 min_slack=min(x["min_slack"] for x in items if x["seams"]),
                 max_slack=max(x["max_slack"] for x in items),
                 better=sum(x["saved"]>0 for x in items),
                 worse=sum(x["saved"]<0 for x in items))
    return total

def score(root,build,control):
    old=json.loads((control/"events.json").read_text())["observed"]
    raw,groups,metrics,totals={}, {}, {}, {}
    for donor,tag,end,i,name,layer,native,origin,gates in cases(root):
        fixture=stem(name,layer,"off")
        check((build/(fixture+".layer")).read_text()==layer.render(),"different rendered stimulus")
        if name.startswith("prep_"):
            data=old[f"{name[5:]}_{i:02}"]
        else:
            if fixture not in raw:
                raw[fixture]=load(build,name,layer,"off")
            data=raw[fixture]
        key=f"{donor}_{tag}_{end}"
        if end==636:
            ref=data
            prior=None
        item=result(data,layer,native,origin,gates,end,ref,prior)
        if end==636:
            prior=item["seams"]
        item["fixture"]=fixture
        groups.setdefault(key,{})[i]=item
    for donor in DONORS:
        for tag in ISOLATED:
            for end in CUTS if tag==SHAPE else (636,):
                key=f"{donor}_{tag}_{end}"
                values=groups[key]
                check(len(values)==12,"incomplete donor")
                total=totals[key]=summary(values.values())
                hot=totals[f"{donor}_hot611_636"]
                total.update(gain_vs_hot=hot["joined"]-total["joined"],
                             plan_gain_vs_hot=hot["planned"]-total["planned"])
                metrics.update({key+"_"+k:v for k,v in total.items()})
        for i in range(12):
            serial,both,q4,q6=[groups[f"{donor}_{tag}_636"][i]["metrics"] for tag in ISOLATED]
            check(q4["joined"]+q6["joined"]==serial["joined"]+both["joined"] and
                  q4["hits"]+q6["hits"]==both["hits"],"isolation did not recombine")
    for k in ("words","visits","jobs","requests","stops","wrap","posts",*ERRORS):
        metrics[k]=sum(d["end"][k] for d in raw.values())
    reused={v["fixture"] for group in groups.values() for v in group.values()
            if v["fixture"].startswith("prep_")}
    metrics.update(new_cases=len(raw),reused_cases=len(reused),calendars=sum(map(len,groups.values())))
    return dict(observed=raw),dict(metrics=metrics,totals=totals,layers=groups)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","control","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    raw,summary_data=score(args.root.resolve(),args.build.resolve(),args.control)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary_data)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
