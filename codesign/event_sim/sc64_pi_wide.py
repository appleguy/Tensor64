"""Match the same PI request to disjoint scanout at the actual boot widths.

The sample preceding a transfer and the one after its join bound scanout
position. Phase overlap is a geometric estimate. No single transfer resolves
the display's internal read timing, DRAM row number or arbiter priority.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .sc64_joint_service import MHZ, MIB, intersect, rate, span, summary

FIRST, END, PERIOD = 37, 511, 526
FRAME = (0x292a00, 0x2dda40, 0x700000)
ROW = 1280
WIDTHS = (27648, 80640, 52224)
SEAM = FIRST + 2 * (3*MIB - FRAME[1])/ROW


def display(frame):
    """Half-line intervals at one row per two half-lines, including the split row."""
    if frame == 1:
        return [(FIRST, SEAM, 2), (SEAM, END, 3)]
    return [(FIRST, END, FRAME[frame]//MIB)]


def occupancy(frame, bank, lo, hi, guard=2):
    if not (0 <= lo < PERIOD and 0 <= hi < PERIOD):
        raise ValueError("scan position outside field")
    width = (hi-lo) % PERIOD
    if not 0 < width < PERIOD//2:
        raise ValueError("ambiguous field interval")
    total = matched = 0
    interval = (lo,lo+width)
    label = "edge"
    for cycle in (0,PERIOD):
        for a,b,region in display(frame):
            n = intersect(interval,(a+cycle,b+cycle))
            total += n
            if bank == region:
                matched += n
            if lo >= a+cycle+guard and lo+width <= b+cycle-guard:
                label = "same" if bank==region else "other"
        if (lo >= END+cycle-PERIOD+guard and lo+width <= FIRST+cycle-guard):
            label = "blank"
    return dict(scan=label,active=total/width,shared=matched/width,half_lines=width)


def inspect(c,index,guard):
    frame,rot = c["frame"],c["rot"]
    if c["view"]["origin"] != FRAME[frame] or c["chunk"] not in WIDTHS:
        raise ValueError("unrecognized display or width")
    direction = int(index>=36)
    last = c["stamps"]["pre_line"]
    rows = []
    for p in c["pi"]:
        bank = p["dram"]//MIB
        if (p["dram"]+p["bytes"]-1)//MIB != bank or bank not in (0,2,3,6):
            raise ValueError("destination not contained in one test region")
        phase=occupancy(frame,bank,last,p["vi"],guard)
        rows.append(dict(case=c["case"],frame=frame,rotation=rot,direction=direction,
                         id=p["id"],bytes=p["bytes"],cart=p["cart"],dram=p["dram"],
                         bank=bank,vi=[last,p["vi"]],service=p["service"],
                         mid=mean(p["service"]),bracket=p["idle_hi"]-p["busy_lo"],
                         gap=p["gap"],initial_busy=bool(p["status"]&1),**phase))
        last=p["vi"]
    ticks=c["pi"][-1]["join_hi"]-c["pi"][0]["launch_lo"]
    elapsed=dict(frame=frame,rotation=rot,direction=direction,bytes=c["chunk"],
                 ticks=ticks,service=sum(r["mid"] for r in rows),
                 gaps=sum(mean(r["gap"]) for r in rows[1:]),
                 mbps=rate(c["check"]["pi_bytes"],ticks))
    return rows,elapsed


def contrasts(rows):
    if not rows:
        return None
    weight=sum(r["bytes"] for r in rows)
    mid=summary(r["delta_mid"] for r in rows)
    a,b=sum(r["mid"] for r in rows),sum(r["ref_mid"] for r in rows)
    return dict(n=len(rows),effect_count=mid,us=mid["mean"]/MHZ,
                more=sum(r["delta"][0]>0 for r in rows),less=sum(r["delta"][1]<0 for r in rows),
                rate=rate(weight,a),control_rate=rate(weight,b),pct=100*(a/b-1),
                mean_bracket=[mean(r["delta"][j] for r in rows) for j in (0,1)])


def score(measured,guard=2):
    if not measured["timing_usable"] or len(measured["cases"])!=72:
        raise ValueError("complete wide image required")
    rows,trains,matched = [],[],[]
    groups=defaultdict(dict)
    for index,c in enumerate(measured["cases"]):
        records,train=inspect(c,index,guard)
        key=(train["direction"],c["rot"],c["chunk"])
        if c["frame"] in groups[key]:
            raise ValueError("repeated arm")
        groups[key][c["frame"]] = (records,train)
        rows.extend(records)
        trains.append(train)
    if len(groups)!=24 or len(rows)!=2688:
        raise ValueError("missing PI requests")
    for group in groups.values():
        ref,control=group[2]
        for frame in (0,1):
            samples,train=group[frame]
            train["delta_count"]=train["ticks"]-control["ticks"]
            for r,f in zip(samples,ref,strict=True):
                if any(r[k]!=f[k] for k in ("bytes","id","cart","dram")):
                    raise ValueError("control differs in more than scanout")
                matched.append(dict(**r,ref=f["case"],ref_mid=f["mid"],ref_scan=f["scan"],
                    delta=span(r["service"],f["service"]),delta_mid=r["mid"]-f["mid"]))
    result = dict(mechanism="PI LEN to DMA completion bounded by polling; PI-only throughout",
                  guard=guard,seam=SEAM,frame=FRAME,active_half_lines=END-FIRST,
                  field=PERIOD,units="CP0 Count and decimal MB/s",trains=trains,
                  rows=rows,matched=matched,by_size={})
    metrics = dict(cases=len(trains),requests=len(rows),paired=len(matched),
                   first_busy=sum(r["initial_busy"] for r in rows),seam=SEAM)
    for size in WIDTHS:
        sample=[r for r in matched if r["bytes"]==size]
        control=[r for r in rows if r["bytes"]==size and r["frame"]==2]
        slices = {}
        for label,group in (("all",sample),("frame0",[r for r in sample if r["frame"]==0]),
                            ("frame1",[r for r in sample if r["frame"]==1]),
                            ("before",[r for r in sample if r["frame"]==1 and r["bank"]==2]),
                            ("after",[r for r in sample if r["frame"]==1 and r["bank"]==3])):
            slices[label]={phase:contrasts([r for r in group if r["scan"]==phase])
                           for phase in ("same","other","blank","edge")}
        slices["same_control_active"]=contrasts([r for r in sample if r["scan"]=="same"
                                                 and r["ref_scan"]=="other"])
        slices["separate_both_active"]=contrasts([r for r in sample
                                                  if r["scan"]==r["ref_scan"]=="other"])
        slices["crossing"]={}
        for side,bank in (("before",2),("after",3)):
            where=[r for r in sample if r["frame"]==1 and r["bank"] in (2,3)
                   and r["scan"] in ("other","same") and r["ref_scan"]=="other"
                   and (r["bank"]==bank)==(r["scan"]=="same")]
            slices["crossing"][side]={label:contrasts([r for r in where if r["scan"]==label])
                                      for label in ("same","other")}
        slices["blank_both"]=contrasts([r for r in sample if r["scan"]==r["ref_scan"]=="blank"])
        slices["display_region_blank"]=contrasts([r for r in sample if r["scan"]=="blank"
            and any(b==r["bank"] for _,_,b in display(r["frame"]))])
        slices["train_delta_count"]={frame:summary(t["delta_count"] for t in trains
            if t["frame"]==frame and t["bytes"]==size) for frame in (0,1)}
        slices["control_rate"]=rate(size*len(control),sum(r["mid"] for r in control))
        slices["control_train_rate"]=summary(t["mbps"] for t in trains
                                              if t["frame"]==2 and t["bytes"]==size)
        slices["control_bracket"]=summary(r["bracket"] for r in control)
        result["by_size"][size]=slices
        for phase,cohort in slices["all"].items():
            key=f"pi{size}_{phase}"
            metrics[f"{key}_requests"]=cohort["n"] if cohort else 0
            if cohort:
                metrics.update({f"{key}_delta_us":cohort["us"],f"{key}_rate":cohort["rate"],
                                f"{key}_delta_pct":cohort["pct"],f"{key}_positive":cohort["more"]})
        for phase in ("same_control_active","separate_both_active","blank_both"):
            cohort=slices[phase]
            if cohort:
                metrics[f"pi{size}_{phase}_delta_us"]=cohort["us"]
    return result, metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--guard",type=int,default=2)
    args=parser.parse_args()
    folder=args.directory
    raw=json.loads((folder/"comparison.json").read_bytes())
    study,metrics=score(raw,args.guard)
    for filename,item in (("score.json",study),("tracking-metrics.json",metrics)):
        (folder/filename).write_text(json.dumps(item,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.19
