"""Conservative PI route/slot causality from the lossless two-token lever8 v2 trace.

The stamps locate events at the CPU software interface. A route's age since
publication is not a scheduler *wait*, and SP/PI bus busy is not observed.
Retirement matches ring generation by load-3 only on baseline 3x3 topology.
"""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path

from .ingest_tick_evidence import fields, int_field, CP0_TICKS_PER_MS

M=1<<32

def analyze(log:Path)->dict:
    meta=[];cfg=[];ev=[]
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("T64EDGE,META,"):meta.append(fields(line))
        if line.startswith("T64TICK,CONFIG,"):cfg.append(fields(line))
        if line.startswith("T64EDGE,EVENT,"):
            f=fields(line)
            ev.append({k:int_field(f,k) for k in ("tick","event","id","detail","irq")})
    if len(meta)!=1 or len(cfg)!=1 or int_field(meta[0],"lost_main")!=0 or int_field(meta[0],"lost_irq")!=0:
        raise ValueError("lossless route evidence required")
    if cfg[0].get("detail_mode")!="route" or int_field(cfg[0],"schema")!=2:
        raise ValueError("not a bounded route-only lever8 v2 trace")
    if int_field(meta[0],"main")+int_field(meta[0],"irq")!=len(ev):
        raise ValueError("lossless counts mismatch")
    if not ev:raise ValueError("empty route")
    t0=ev[0]["tick"]
    last=None
    for e in ev:
        t=(e["tick"]-t0)%M
        if t>=M//2 or last is not None and t<last:
            raise ValueError("ambiguous CP0 window or non-monotonic route event")
        e["elapsed_tick"]=t
        last=t
    published={};eligible={};completion=None;gaps=[]
    refusal=Counter()
    retires={};pending_slot={}
    programmed={}
    for j,e in enumerate(ev):
        kind,k,t=e["event"],e["id"],e["elapsed_tick"]
        if kind==91:published[k]=t
        elif kind in (72,73):eligible[(k, "shared" if kind==72 else "expert")]=t
        elif kind in (81,82):retires[(k,"shared" if kind==81 else "expert")]=t
        elif kind==69:refusal[(k,e["detail"])]+=1
        elif kind in (92,93):programmed[(k,"shared" if kind==92 else "expert")]=t
        elif kind in (67,68):
            completion=(t,k,"shared" if kind==67 else "expert",j)
        elif kind in (1,66):
            phase="shared" if kind==1 else "expert"
            start=eligible.get((k,phase))
            pub=published.get(k//10)
            # The expert 93 hardware register write is observed before
            # w7's *logical* event66 issue marker, not after it.
            if completion is not None:
                end,prior_key,prior_phase,start_ix=completion
                if t<end:raise ValueError("issue before preceding completion")
                between=ev[start_ix+1:j]
                slot_busy=[x for x in between if x["event"]==69 and x["id"]==k and x["detail"] in (5,8)]
                sd_hold=[x for x in between if x["event"]==69 and x["id"]==k and x["detail"]==3]
                owner=k-3 if phase=="shared" else k-3
                release=next((x for x in between if x["event"]==(81 if phase=="shared" else 82) and x["id"]==owner),None)
                gap={
                  "previous_load":prior_key,"previous_phase":prior_phase,
                  "next_load":k,"next_phase":phase,
                  "duration_ms":round((t-end)/CP0_TICKS_PER_MS,6),
                  "route_age_at_issue_ms":round((t-pub)/CP0_TICKS_PER_MS,6) if pub is not None and pub<=t else None,
                  "eligibility_observation_to_issue_ms":round((t-start)/CP0_TICKS_PER_MS,6) if start is not None and start<=t else None,
                  "slot_refusal_sampled":bool(slot_busy),
                  "rear_or_shared_predecessor":owner,
                  "matching_predecessor_release_seen":release is not None,
                  "sd_hold_sampled":bool(sd_hold),
                  "reason": ("ring_ownership_sample_and_matching_retire" if slot_busy and release is not None
                             else "ring_ownership_sample_only" if slot_busy
                             else "sd_hold_sample" if sd_hold
                             else "no_exclusive_cause_proven"),
                }
                gaps.append(gap)
            # A preceding route publication may be from the previous token,
            # but its *age* cannot be turned into an exposed delay.
            completion=None
    all_eligible=[]
    for g in gaps:
        if g["eligibility_observation_to_issue_ms"] is not None:
            all_eligible.append(g["eligibility_observation_to_issue_ms"])
    categorized=Counter()
    for g in gaps:categorized[g["reason"]]+=g["duration_ms"]
    return {
        "schema":"tick-g3-lossless-route-causality-v1",
        "source":str(log),"events":len(ev),
        "gap_count":len(gaps),"gaps":gaps,
        "intervals_ms_by_sampled_cause":{k:round(v,6) for k,v in categorized.items()},
        "max_eligibility_observation_to_issue_ms":max(all_eligible) if all_eligible else None,
        "median_eligibility_observation_to_issue_ms":sorted(all_eligible)[len(all_eligible)//2] if all_eligible else None,
        "route_publications":len(published),
        "reason_caveat":"Samples of ring refusers/retirement, not continuous PI owner; route age is never priced as scheduler wait.",
        "variant_causality":"baseline 3x3 only; lever7 4x2 and lever3 256 V commands require their own route/device stamps",
        "certified":False,
    }


def main()->None:
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("guest_usb",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    d=analyze(a.guest_usb)
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:d[k] for k in ("events","gap_count","intervals_ms_by_sampled_cause",
                                      "max_eligibility_observation_to_issue_ms","certified")},sort_keys=True))

if __name__=="__main__":main()
