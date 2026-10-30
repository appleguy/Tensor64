#!/usr/bin/env python3
"""Reconcile legacy eight staged USGS rows with scoped SCO-309 split.

Immutable review receipt only. Previously assigned INNER_DEV is never
reassigned. Source/rights checks are assistant-level primary checks, not
independent human certification.
"""
import hashlib
import json
import pathlib
from collections import Counter


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def review(original:pathlib.Path,source_receipt:pathlib.Path,out:pathlib.Path):
    if out.exists():raise FileExistsError("review is immutable")
    source_doc=json.loads(source_receipt.read_text())
    pinned={x["sha256"] for x in source_doc["snapshots"]}
    source_names={x["name"] for x in source_doc["snapshots"]}
    if source_names!={"water","earthquake","volcano","groundwater"}:
        raise ValueError("unexpected staged source set")
    records=[json.loads(s) for s in original.read_text().splitlines() if s.strip()]
    if len(records)!=8 or len(set(r["source_id"] for r in records))!=8:
        raise ValueError("staged eight changed")
    outcomes=[]
    for r in records:
        if r["source_evidence_hash"] not in pinned or r["approved_for_healing"] is not False:
            raise ValueError("invalid input rights/review provenance")
        key=r["source_id"].split("-")[0]
        if key=="earthquake":
            if r["role"]!="train":
                raise ValueError("earthquake staged role changed")
            status="assistant_primary_source_supported_pending_production_clearance"
            reason="USGS earthquake source independently checked against original publication; same fact family as new quake train rows, not a novel family"
        elif key=="water":
            status="hold_original_pdf_source_specific_visual_check_and_hydrology_dedup"
            reason="NOAA water-cycle source corroborates the scientific meaning, but original staged USGS PDF source-specific review and broader hydrology dedup not complete"
        elif key=="volcano":
            if r["role"]!="inner_dev":raise ValueError("volcano role changed")
            status="hold_inner_dev_earth_geoscience_family_overlap"
            reason="Volcano source is accurate but broad geology domain overlaps earthquake TRAIN, so not eligible as disjoint validation"
        elif key=="groundwater":
            if r["role"]!="inner_dev":raise ValueError("groundwater role changed")
            status="hold_inner_dev_earth_water_family_overlap"
            reason="Groundwater source is accurate but broad water/ground domain overlaps hydro/salinity TRAIN; not disjoint validation"
        else:
            raise ValueError("unrecognized source staged row")
        outcomes.append({"source_id":r["source_id"],"original_role":r["role"],
                         "source_group":r["source_group"],"source_evidence_hash":r["source_evidence_hash"],
                         "source_sha256":r["source_sha256"],
                         "disposition":status,"reason":reason,
                         "role_mutated":False,"production_approved":False})
    result={"schema":"sco309-staged-usgs-disposition-v1",
            "original_registry_sha256":sha(original),
            "original_source_staging_receipt_sha256":sha(source_receipt),
            "rows":outcomes,"counts":dict(Counter(x["disposition"] for x in outcomes)),
            "independent_human_review":False,
            "production_approval":False,
            "no_original_roles_rewritten":True,
            "scoped_pilot_training_use":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result["counts"],indent=2))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=pathlib.Path,required=True)
    p.add_argument("--sources",type=pathlib.Path,required=True)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    review(a.registry,a.sources,a.out)
