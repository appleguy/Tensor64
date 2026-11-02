"""Independent dependency-free private numeric readback; never prints source rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

EXPECTED_ROLES=("BF16","Q8_0","Q8_K_XL")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def run():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    arg=p.parse_args()
    report_path=arg.out/"UNCLEAN_C1_BYTE_PREFIX_BOUNDS_AGGREGATE_V1.json"
    rows_path=arg.out/"UNCLEAN_C1_BYTE_PREFIX_BOUNDS_PRIVATE_V1.jsonl"
    report=json.loads(report_path.read_text(encoding="utf8"))
    if report["GPU_used"] is not False or report["student_training_authorized"] is not False:
        raise ValueError("C1 scoring-only role unexpectedly changed")
    if report["private_numeric_only_row_sha256"]!=sha(rows_path):
        raise ValueError("Versioned private numeric rows differ from receipt")
    if report["frozen_plan_sha256"]!="7a41faa6d6997f985bce7c98dfed7ed1bcc6b3788610e6ffa6d9778b70f7d901":
        raise ValueError("Result not bound to preregistered plan")
    if report["prior_goldmap_private_sha256"]!="378cae79ff52da2d5932612ab4b33356d096979a17b8601bf6ed68ec7b4d6e04":
        raise ValueError("Earlier private C1 per-position source changed")
    records=[json.loads(s) for s in rows_path.read_text(encoding="utf8").splitlines() if s.strip()]
    if len(records)!=216 or report["rows_written"]!=216:
        raise ValueError("Incomplete three-arm panel")
    by_model=defaultdict(list)
    models=Counter()
    families={}
    for r in records:
        if r["model"] not in EXPECTED_ROLES or r["scoring_only_source_role"] is not True:
            raise ValueError("Model or data-role drift")
        model=r["model"]
        by_model[model].append(r)
        models[model]+=1
        fam=r["family"]
        key=r["row_index"]
        if (not isinstance(key,int) or key<0 or key>=660 or
            not isinstance(r["row_key_sha256"],str) or len(r["row_key_sha256"])!=64):
            raise ValueError("Improper numeric source key")
        if not (0<=r["ordinary_exact_byte_prefix_lower"]<=r["byte_prefix_upper_conservative"]<=1):
            raise ValueError("Invalid byte prefix interval")
        part=(r["native_first_token_exact_piece"]+r["native_first_token_teacher_longer"]+
              r["uncertain_shorter_ordinary"]+r["uncertain_other_special_or_orphan"]+
              r["incompatible_first_token"])
        if abs(part-1)>2e-8:
            raise ValueError("First-token mass partition not conserved")
        if abs(r["ordinary_exact_byte_prefix_lower"] -
               (r["native_first_token_exact_piece"]+r["native_first_token_teacher_longer"]))>2e-10:
            raise ValueError("Prefix lower bound arithmetic drift")
        hi=min(1,r["ordinary_exact_byte_prefix_lower"]+
               r["uncertain_shorter_ordinary"]+r["uncertain_other_special_or_orphan"])
        if abs(r["byte_prefix_upper_conservative"]-hi)>2e-10:
            raise ValueError("Prefix upper bound arithmetic drift")
        if (r["gold_relation"]=="teacher_piece_longer_than_student_piece" and
            r["native_source_gold_probability"]>r["ordinary_exact_byte_prefix_lower"]+1e-10):
            raise ValueError("Teacher-longer source gold not in one-hop byte-prefix lower bound")
        if (r["cohort"]=="mismatch" and
            r["gold_relation"] not in ("teacher_piece_longer_than_student_piece",
                                        "student_piece_longer_needs_teacher_completion")):
            raise ValueError("Mismatch semantics changed")
        families.setdefault(model,{})[key]=(fam,r["cohort"],r["gold_relation"],r["row_key_sha256"])
    if set(models)!=set(EXPECTED_ROLES) or any(v!=72 for v in models.values()):
        raise ValueError("Not 72 rows per quant")
    for a in EXPECTED_ROLES[1:]:
        if families[a]!=families["BF16"]:
            raise ValueError("Teacher variants not paired on same identities/labels")
    for model,part in by_model.items():
        if len({r["row_index"] for r in part})!=72:
            raise ValueError("Duplicate source row")
        mis=[r for r in part if r["cohort"]=="mismatch"]
        ctrl=[r for r in part if r["cohort"]=="matched_control"]
        if len(mis)!=24 or len(ctrl)!=48 or sum(
           r["gold_relation"]=="teacher_piece_longer_than_student_piece" for r in mis)!=23:
            raise ValueError("24 mismatch split changed")
        cf=Counter(r["family"] for r in ctrl)
        if len(cf)!=6 or any(n!=8 for n in cf.values()):
            raise ValueError("Eight controls per family prerequisite not met")
        for cohort,pieces in (("mismatch",mis),("matched_control",ctrl)):
            summary=report["summary"][model][cohort]
            if summary["rows"]!=len(pieces):
                raise ValueError("Aggregate cohort count mismatch")
            if summary["whitespace_begins"]!=sum(
                x["gold_piece_begins_ascii_whitespace"] for x in pieces):
                raise ValueError("Whitespace-start aggregate mismatch")
            for field,check in (("ordinary_exact_byte_prefix_lower","prefix"),
                                ("unconditional_firsthop_Ultra_gold_mass","firsthop"),
                                ("prefix_lower_minus_firsthop","difference")):
                median=statistics.median([x[field] for x in pieces])
                if abs(median-summary["metrics"][field]["median"])>1e-12:
                    raise ValueError("Median recomputation mismatch: "+check)
            outside=sum(r["unconditional_firsthop_Ultra_gold_mass"]<
                        r["ordinary_exact_byte_prefix_lower"]-1e-10 or
                        r["unconditional_firsthop_Ultra_gold_mass"]>
                        r["byte_prefix_upper_conservative"]+1e-10 for r in pieces)
            if outside!=summary["approx_outside_byteprefix_bounds"]:
                raise ValueError("Approximation-outside-byte-prefix aggregate mismatch")
    print("PREFIX_BOUNDS_INDEPENDENT_READBACK_OK",json.dumps({
      "aggregate_sha256":sha(report_path),"private_rows_sha256":sha(rows_path),
      "per_model_rows":dict(models),
      "mismatches_each":24,"teacher_longer_mismatches_each":23,
      "matched_controls_each":48,"source_families":6,
      "training_authorized":False,"GPU_used":False},sort_keys=True))


if __name__=="__main__":
    run()
