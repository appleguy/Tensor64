#!/usr/bin/env python3
"""Join six individually lossless route/CPU captures without inventing device prices.

One route capture plus disjoint CPU class mask captures must cover all ten
classes. Measurements are *not* averaged across different instrumented ROMs:
class-specific service candidates retain the exact arm and capture provenance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from .ingest_tick_evidence import KIND_NAMES, SCHEMA


def merge(paths: list[Path]) -> dict:
    if not paths:
        raise ValueError("no capture inputs")
    route=None
    selected={}
    masks=0
    sources=[]
    for p in paths:
        raw=p.read_bytes()
        receipt=json.loads(raw)
        if receipt.get("schema")!=SCHEMA or receipt.get("source_schema")!=2:
            raise ValueError(f"legacy or unknown capture schema: {p}")
        if receipt.get("lost_events")!=0 or receipt.get("certificate_valid") is not False:
            raise ValueError(f"lost/unproven capture is not mergeable: {p}")
        gate=receipt.get("verification",{})
        if (gate.get("fully_verified") is not True or
            gate.get("t75_count")!=128 or gate.get("guard_checked")!=255 or
            gate.get("guard_passed")!=255 or
            type(gate.get("rdram_highwater_bytes")) is not int or
            not 0 < gate["rdram_highwater_bytes"] <= 7_597_480):
            raise ValueError(f"missing physical full T75, guard or RAM gate: {p}")
        services=receipt.get("service_classes",[])
        if (len(services)!=10 or
            [s.get("name") for s in services]!=list(KIND_NAMES) or
            [s.get("kind") for s in services]!=list(range(10))):
            raise ValueError(f"incomplete service aggregates: {p}")
        mask=receipt.get("detail_class_mask")
        mode=receipt.get("detail_mode")
        if mode=="route":
            if mask!=0 or route is not None:
                raise ValueError("need exactly one nonduplicated route capture")
            if (receipt.get("route_to_pi_intervals",0)<=0 or
                receipt.get("route_publications",0)<=0 or
                receipt.get("eligibility_stamps",0)<=0):
                raise ValueError(f"route capture contains no complete issue/publish/eligibility evidence: {p}")
            route={"capture":str(p),"route_to_pi_intervals":receipt["route_to_pi_intervals"],
                   "route_publications":receipt["route_publications"],
                   "eligibility_stamps":receipt["eligibility_stamps"],
                   "retirement_stamps":receipt["retirement_stamps"]}
        elif mode=="cpu":
            if type(mask) is not int or mask <=0 or mask >= (1<<10) or mask.bit_count()>2:
                raise ValueError(f"invalid CPU class mask: {p}")
            if mask & masks:
                raise ValueError(f"duplicated CPU class: {p}")
            masks|=mask
            for i in range(10):
                if mask & (1<<i):
                    name=KIND_NAMES[i]
                    pair_count=receipt.get("pair_count_by_kind",{}).get(name,0)
                    if pair_count<=0:
                        raise ValueError(f"no bounded detailed sample for {name}: {p}")
                    selected[name]={
                        "capture":str(p),"count":pair_count,
                        "service_aggregate":services[i],
                        "scope":"software_observed_candidate_not_exclusive_device",
                    }
        else:
            raise ValueError(f"unknown mode {mode} in {p}")
        sources.append({"path":str(p),"sha256":hashlib.sha256(raw).hexdigest(),
                        "detail_mode":mode,"mask":mask,
                        "wall_ms_per_token":receipt.get("token_wall_ms"),
                        "rdram_highwater_bytes":gate["rdram_highwater_bytes"]})
    if route is None or masks !=(1<<10)-1:
        missing=[KIND_NAMES[k] for k in range(10) if not masks & (1<<k)]
        raise ValueError(f"incomplete captures: route_present={route is not None}, missing={missing}")
    return {
        "schema":"g3-tick-multicapture-prices-v1",
        "status":"CAPTURE_SET_COMPLETE_DEVICE_EXCLUSIVE_PRICES_MISSING",
        "all_128_t75_and_255_guards_verified":True,
        "route":route,"cpu_class_coverage_mask":masks,"cpu_class_candidates":selected,
        "captures":sources,"capture_count":len(sources),
        "cpu_exclusive_utilization_percent":None,
        "rsp_exclusive_utilization_percent":None,
        "sp_dma_exclusive_utilization_percent":None,
        "pi_exclusive_utilization_percent":None,
        "unpriced_resource_obligations":[
            "RSP execution begin/end in guest RSP clock",
            "SP DMA physical in/out start and observed completion bound",
            "PI bus ownership and device-exclusive overlap",
            "CPU main span IRQ-preemption subtraction when applicable",
        ],
        "certified":False,
    }


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=merge(args.inputs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({x:result[x] for x in ("status","capture_count",
                                           "cpu_class_coverage_mask","certified")},sort_keys=True))


if __name__=="__main__":
    main()
