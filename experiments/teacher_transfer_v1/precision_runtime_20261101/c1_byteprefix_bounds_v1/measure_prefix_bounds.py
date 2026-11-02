"""Source-pinned C1 teacher byte-prefix lower/upper bounds (WRX CPU, no GPU)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GOLDMAP = HERE.parent / "c1_goldmap_strata_v1"
sys.path.insert(0, str(GOLDMAP))
import c1_full_logit_goldmap_audit as base

ROOT = base.ROOT
PVT = ROOT / "CPU_C1_GOLDMAP_20261102_01"
PREVIOUS_ROWS = PVT / "UNCLEAN_C1_PRIVATE_GOLDMAP_ROWS_V1.jsonl"
PREVIOUS_AGG = PVT / "UNCLEAN_C1_AGGREGATE_STRATA_V1.json"
REF_ROW_SHA = "378cae79ff52da2d5932612ab4b33356d096979a17b8601bf6ed68ec7b4d6e04"
REF_AGG_SHA = "1aa63ec2e37ab4ce1db4f784573ccc773adb01b072734f024aeef1caf3b80b34"
EXPECTED_SOURCE_FAMILIES = 6
CONTROL_PER_FAMILY = 8


def _checked_references():
    for path, expected in base.PINS.items():
        if not path.is_file() or base.sha(path) != expected:
            raise ValueError("Pinned original drift: "+str(path))
    if base.sha(PREVIOUS_ROWS) != REF_ROW_SHA or base.sha(PREVIOUS_AGG) != REF_AGG_SHA:
        raise ValueError("Source C1 numeric gold audit drift")
    agg = json.loads(PREVIOUS_AGG.read_text(encoding="utf8"))
    if (agg["frozen_mask_selected_rows"] != 606 or agg["unreachable_Ultra_ordinary_ids"] != 49
            or agg["new_GPU_used"] is not False):
        raise ValueError("Goldmap source classification drift")
    return agg


def _selected_rows(contexts, mask, mapid):
    qualified=[]
    for j,(context,row) in enumerate(contexts):
        if not mask[j]:
            continue
        teacher_gold=int(row["source_native_gold_id"])
        student_gold=int(row["student_native_gold_id"])
        if not (2<=student_gold<base.ULTRA and 0<=teacher_gold<base.WIDTH):
            raise ValueError("Invalid qualified ordinary-gold IDs")
        match=mapid[teacher_gold]==student_gold
        qualified.append((j,context,row,match))
    if len(qualified)!=606 or sum(not x[3] for x in qualified)!=24:
        raise ValueError("Original 582/606 direct gold mapping disagrees")
    families=sorted({x[1]["source_family"] for x in qualified})
    if len(families)!=EXPECTED_SOURCE_FAMILIES:
        raise ValueError("Unexpected source-family denominator")
    selected=[(j,context,row,"mismatch") for j,context,row,match in qualified if not match]
    for family in families:
        control=[(j,context,row,"matched_control") for j,context,row,match in qualified
                 if match and context["source_family"]==family]
        if len(control)<CONTROL_PER_FAMILY:
            raise ValueError("Underpopulated matched-control family")
        selected.extend(sorted(control,key=lambda x:x[0])[:CONTROL_PER_FAMILY])
    selected.sort(key=lambda x:(x[0],x[3]))
    if len(selected)!=24+EXPECTED_SOURCE_FAMILIES*CONTROL_PER_FAMILY:
        raise ValueError("Selection cardinality mismatch")
    return selected, families


def _masks_for_goal(u: bytes, source_pieces, ordinary_ids, unknown_ids):
    if len(u)==0:
        raise ValueError("Empty Ultra ordinary gold piece")
    equal, longer, shorter, incompatible = [], [], [], []
    for i in ordinary_ids:
        raw=source_pieces[i]
        if raw == u:
            equal.append(i)
        elif raw.startswith(u):
            longer.append(i)
        elif len(raw)<len(u) and u.startswith(raw):
            shorter.append(i)
        else:
            incompatible.append(i)
    cover=len(equal)+len(longer)+len(shorter)+len(incompatible)+len(unknown_ids)
    if cover!=base.WIDTH:
        raise ValueError("Native first-token partition missing classes")
    return {"equal":np.asarray(equal,dtype=np.int32),
            "longer":np.asarray(longer,dtype=np.int32),
            "shorter":np.asarray(shorter,dtype=np.int32),
            "incompatible":np.asarray(incompatible,dtype=np.int32),
            "unknown":np.asarray(unknown_ids,dtype=np.int32)}


def _describe(xs):
    if not xs: return {"count":0}
    arr=np.asarray(xs,dtype=np.float64)
    return {"count":len(xs),
            "mean":float(arr.mean()),"median":float(np.median(arr)),
            "p05":float(np.percentile(arr,5)),
            "p95":float(np.percentile(arr,95)),
            "min":float(arr.min()),"max":float(arr.max())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    opts=ap.parse_args()
    if opts.out.exists():
        raise FileExistsError("Create-only private experiment output")
    old=_checked_references()
    contexts,mask=base.validate_rows()
    source=json.loads(base.TOKENIZER.read_text(encoding="utf8"))
    target=json.loads(base.STUDENT.read_text(encoding="utf8"))
    mapping=np.asarray(json.loads(base.BPM.read_text(encoding="utf8"))["source_to_student_or_residual"],dtype=np.int32)
    if mapping.shape!=(base.WIDTH,) or int((mapping==base.ULTRA).sum())!=3106 or 1 in mapping:
        raise ValueError("Source mapping changed")
    selected,families=_selected_rows(contexts,mask,mapping)
    decoder=base.glyph_to_byte()
    specials={int(x["id"]) for x in source.get("added_tokens",[])}
    source_bytes={int(idx):base.bytes_of(piece,decoder) for piece,idx in source["model"]["vocab"].items()
                  if int(idx) not in specials}
    ultra_bytes={int(idx):base.bytes_of(piece,decoder) for piece,idx in target["model"]["vocab"].items()
                 if int(idx)>1}
    ordinary_ids=sorted(source_bytes)
    unknown_ids=sorted(set(range(base.WIDTH))-set(ordinary_ids))
    if any(not x or len(x)==0 for x in source_bytes.values()):
        raise ValueError("Ordinary source ByteLevel emitted empty or unknown token")
    if len(source_bytes)!=len(set(source_bytes)):
        raise ValueError("Native ordinary vocab ID collision")
    if 124900 not in unknown_ids:
        raise ValueError("Teacher EOT not explicitly in special/unknown bucket")
    cache={}
    sample_rows=[]
    diff_bf16={}
    for model,path in base.FILES.items():
        matrix=base.read_logits(path)
        for j,context,row,kind in selected:
            goal_id=int(row["student_native_gold_id"])
            source_id=int(row["source_native_gold_id"])
            u=ultra_bytes.get(goal_id)
            if u is None or not u:
                raise ValueError("Missing Ultra gold ordinary bytes")
            if u not in cache:
                cache[u]=_masks_for_goal(u,source_bytes,ordinary_ids,unknown_ids)
            masks=cache[u]
            raw=np.asarray(matrix[j],dtype=np.float64)
            if not np.isfinite(raw).all() or raw.max()>0.001:
                raise ValueError("Source 128K logp invalid")
            p=np.exp(raw)
            mass=float(p.sum())
            if abs(mass-1)>5e-5:
                raise ValueError("Native 128K probability mass not normalized")
            parts={key:float(p[ids].sum()/mass) for key,ids in masks.items()}
            if abs(sum(parts.values())-1)>2e-8:
                raise ValueError("Native first-byte partition doesn't close")
            lower=parts["equal"]+parts["longer"]
            uncertain=parts["shorter"]+parts["unknown"]
            upper=min(1.,lower+uncertain)
            approx=float(p[mapping==goal_id].sum()/mass)
            teacher_gold=float(p[source_id]/mass)
            if lower<0 or upper<lower or upper>1+1e-12 or approx<0 or approx>1:
                raise ValueError("Invalid prefix bound probability")
            # Checking the gold length relation does not require source text.
            relation=base.prefix_class(source_bytes.get(source_id),u,int(mapping[source_id]))
            if kind=="mismatch" and relation not in (
                  "teacher_piece_longer_than_student_piece",
                  "student_piece_longer_needs_teacher_completion"):
                raise ValueError("New mismatch relation outside pinned 23+1 classes")
            rec={"model":model,"row_index":int(j),
                 "row_key_sha256":hashlib.sha256(
                      (context["sample_id"]+":"+str(row["teacher_logits_index"])+":"+
                       str(row["student_position"])).encode("utf8")).hexdigest(),
                 "family":context["source_family"],"cohort":kind,
                 "gold_byte_length":len(u),
                 "gold_piece_begins_ascii_whitespace":u[0] in base.WHITESPACE,
                 "gold_relation":relation,
                 "native_full_mass_error":abs(mass-1),
                 "ordinary_exact_byte_prefix_lower":lower,
                 "byte_prefix_upper_conservative":upper,
                 "uncertain_shorter_ordinary":parts["shorter"],
                 "uncertain_other_special_or_orphan":parts["unknown"],
                 "native_first_token_exact_piece":parts["equal"],
                 "native_first_token_teacher_longer":parts["longer"],
                 "incompatible_first_token":parts["incompatible"],
                 "unconditional_firsthop_Ultra_gold_mass":approx,
                 "prefix_lower_minus_firsthop":lower-approx,
                 "native_source_gold_probability":teacher_gold,
                 "student_BPE_canonical_token_probability_established":False,
                 "scoring_only_source_role":True}
            sample_rows.append(rec)
            if model=="BF16":
                diff_bf16[j]=rec
    if len(sample_rows)!=(24+48)*3:
        raise ValueError("Three-arm matched cohort incomplete")
    for model in base.FILES:
        sub=[x for x in sample_rows if x["model"]==model]
        if len(sub)!=72 or len({x["row_index"] for x in sub})!=72:
            raise ValueError("Model row uniqueness changed")
        if (sum(x["cohort"]=="mismatch" for x in sub)!=24 or
            sum(x["gold_relation"]=="teacher_piece_longer_than_student_piece" and x["cohort"]=="mismatch" for x in sub)!=23):
            raise ValueError("Mismatches not 23+1")
    if any({x["row_index"] for x in sample_rows if x["model"]==model}!=set(diff_bf16) for model in base.FILES):
        raise ValueError("Model rows not paired to original BF16 indices")
    grouped=defaultdict(list)
    for rec in sample_rows:
        grouped[(rec["model"],rec["cohort"])].append(rec)
    metrics=("ordinary_exact_byte_prefix_lower","byte_prefix_upper_conservative",
             "uncertain_shorter_ordinary","uncertain_other_special_or_orphan",
             "unconditional_firsthop_Ultra_gold_mass","prefix_lower_minus_firsthop",
             "native_source_gold_probability","native_first_token_teacher_longer")
    summary={}
    for (model,cohort), recs in grouped.items():
        summary.setdefault(model,{})[cohort]={
          "rows":len(recs),
          "whitespace_begins":sum(x["gold_piece_begins_ascii_whitespace"] for x in recs),
          "approx_outside_byteprefix_bounds":sum(
              x["unconditional_firsthop_Ultra_gold_mass"] < x["ordinary_exact_byte_prefix_lower"]-1e-10
              or x["unconditional_firsthop_Ultra_gold_mass"] > x["byte_prefix_upper_conservative"]+1e-10
              for x in recs),
          "exact_prefix_lower_exceeds_firsthop":sum(
              x["prefix_lower_minus_firsthop"]>1e-9 for x in recs),
          "metrics":{key:_describe([r[key] for r in recs]) for key in metrics}}
    import os
    prev=os.umask(0o077)
    try:
        opts.out.mkdir(parents=True,mode=0o700)
    finally:
        os.umask(prev)
    private=opts.out/"UNCLEAN_C1_BYTE_PREFIX_BOUNDS_PRIVATE_V1.jsonl"
    report=opts.out/"UNCLEAN_C1_BYTE_PREFIX_BOUNDS_AGGREGATE_V1.json"
    with private.open("x",encoding="utf8") as f:
        for row in sample_rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    result={
        "schema":"tensor64-c1-byteprefix-bounds-24-mismatch-48-fixed-controls-v1",
        "source_scope":"UNCLEAN C1 SCORING ONLY; student training NOT authorized",
        "frozen_plan_sha256":base.sha(HERE/"PLAN.md"),
        "prior_goldmap_aggregate_sha256":REF_AGG_SHA,
        "prior_goldmap_private_sha256":REF_ROW_SHA,
        "source_sha256":{str(k):v for k,v in base.PINS.items()},
        "all_native_128k_classes_normalized":True,
        "original_source_rows":base.ROWS,"original_qualified":606,
        "source_families":families,
        "mismatch_selected":24,"matched_control_selected":48,"controls_per_family":CONTROL_PER_FAMILY,
        "per_model_sample_rows":72,"models":list(base.FILES),
        "private_numeric_only_row_sha256":base.sha(private),
        "rows_written":len(sample_rows),
        "study_limits":[
            "Lower/upper are prefix of decoded visible bytes, NOT probability of emitting canonical Ultra BPE gold ID",
            "Upper treats unknown/orphan and specials as uncertain, never relabels teacher EOT as student EOS",
            "First-hop gold-ID mass is an approximation, need not lie inside the byte-prefix bounds",
            "24 mismatches were identified from the same C1 panel, 48 family controls chosen before probabilities",
            "No conditional follow-on teacher distributions measured: exact multihop continuation remains unproven",
            "Existing original C1 source training-role and disjointness restrictions remain",
        ],
        "summary":summary,
        "GPU_used":False,"student_training_authorized":False,
        "retention":"private receipts through 2026-11-30; preserve originals"
    }
    with report.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    if json.loads(report.read_text(encoding="utf8"))!=result:
        raise IOError("Private output readback failed")
    print("PREFIX_BOUNDS_OK",json.dumps({
        "report_sha256":base.sha(report),
        "private_sha256":base.sha(private),
        "source_document_classes":{"mismatch":24,"controls":48},
        "summary":{m:{c:{"rows":d["rows"],
            "prefix_lower_minus_firsthop_median":d["metrics"]["prefix_lower_minus_firsthop"]["median"],
            "prefix_lower_median":d["metrics"]["ordinary_exact_byte_prefix_lower"]["median"],
            "firsthop_median":d["metrics"]["unconditional_firsthop_Ultra_gold_mass"]["median"],
            "uncertain_shorter_mean":d["metrics"]["uncertain_shorter_ordinary"]["mean"],
            "outside_bounds_count":d["approx_outside_byteprefix_bounds"]}
                         for c,d in cohorts.items()} for m,cohorts in summary.items()}
        },sort_keys=True))


if __name__=="__main__":
    main()
