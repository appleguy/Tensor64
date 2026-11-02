"""Independent original-tokenizer report integrity and aggregate verifier.

No source text read; aggregate-only. Model scored via original 3 separated
source panels, explicit known source scope. Does not rerun tokenization.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path

KNOWN={
 "source_sha":"648ff86c9e2aba8235b328a408b9325bdf9325daccb3168d0a961f20bf704a30",
 "sources":{
  "webdomain_diagnostic":1667,"wikipedia_diagnostic":2499,
  "legacy_713":713}}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--result",type=Path,required=True)
 a=ap.parse_args()
 if sha(a.result)!=KNOWN["source_sha"]:
  raise ValueError("Private research report hash differed from source")
 r=json.loads(a.result.read_text(encoding="utf8"))
 if (r["teacher_model_inference_used"] or r["GPU_used"] or r["source_training_authorized"] or
     r["bootstrap_draws"]!=5000 or r["bootstrap_seed"]!=20261102):
  raise ValueError("Unexpected source role or study method")
 if set(r["cohorts"])!=set(KNOWN["sources"]):
  raise ValueError("Unexpected/missing source panels")
 docs={}
 all8=0
 for name,denom in KNOWN["sources"].items():
  cohort=r["cohorts"][name]
  if cohort["source_matched_common_rows"]!=denom:
   raise ValueError("Source denominator differs on "+name)
  a8=cohort["by_teacher"]["LFM2.5_8B_POST"]
  a24=cohort["by_teacher"]["LFM2.5_24B_POST"]
  abase=cohort["by_teacher"]["LFM2.5_24B_BASE"]
  old=cohort["by_teacher"]["LFM2_24B_OLDER"]
  identity_metrics=("docs","ASCII_bytes","student_tokens","teacher_tokens",
       "aligned_offsets","exact_teacher_piece_occurrence_Ot","teacher_tokens_per_student_token",
       "student_boundary_coverage_Cs","teacher_boundary_retention_Ct")
  if any(a8[k]!=a24[k] for k in identity_metrics):
   raise ValueError("Posttrained 8B/24B tokenizer behavior differs on "+name)
  if a8["student_tokens"]!=abase["student_tokens"]:
   raise ValueError("Student-token cohort mismatch on "+name)
  if abs(a8["student_boundary_coverage_Cs"]-abase["student_boundary_coverage_Cs"])>1e-12:
   raise ValueError("24B Base unexpected difference: "+name)
  for model,rec in cohort["by_teacher"].items():
   if not (rec["docs"]==denom and
       0<=rec["aligned_offsets"]<=min(rec["student_tokens"],rec["teacher_tokens"]) and
       0<=rec["exact_teacher_piece_occurrence_Ot"]<=1):
    raise ValueError("Malformed exact boundary/occurrence for "+model)
   cs=rec["aligned_offsets"]/rec["student_tokens"]
   ct=rec["aligned_offsets"]/rec["teacher_tokens"]
   if abs(cs-rec["student_boundary_coverage_Cs"])>1e-12 or abs(ct-rec["teacher_boundary_retention_Ct"])>1e-12:
    raise ValueError("Inconsistent native alignment aggregate "+model)
  d=old["student_boundary_coverage_Cs"]-a8["student_boundary_coverage_Cs"]
  ci=old["paired_boot95_Cs_delta_vs_LFM2_5_8B_post"]
  if not (d>0 and ci[0]>0 and ci[0]<d<ci[1]):
   raise ValueError("Older LFM CI does not support positive difference")
  all8+=denom
  docs[name]={"n":denom,
      "LFM25_post_Cs":a8["student_boundary_coverage_Cs"],
      "LFM25_base_Cs":abase["student_boundary_coverage_Cs"],
      "LFM2_old_Cs":old["student_boundary_coverage_Cs"],
      "delta_old_minus_lfm25_pp":100*d,
      "paired_CI_pp":[100*x for x in ci],
      "Nemotron_Cs":cohort["by_teacher"]["Nemotron3.5"]["student_boundary_coverage_Cs"],
      "Ling_Cs":cohort["by_teacher"]["Ling3tiny"]["student_boundary_coverage_Cs"],
      "Qwen_Cs":cohort["by_teacher"]["Qwen3.6_Groot"]["student_boundary_coverage_Cs"],
      "unmatched_count":cohort["source_total"]-denom}
 if all8!=4879:
  raise ValueError("Wrong full matched cohort size")
 if any(row["pass"]!=15 for row in r["control_fixture_roundtrip_counts"].values()):
  raise ValueError("Public ASCII control fixtures failed")
 print("INDEPENDENT_LFM24_RESULT_OK",json.dumps(
    {"sha256":sha(a.result),
    "qualified_documents":all8,"panels":docs,
    "no_teacher_inference":True,"no_GPU":True},sort_keys=True))
if __name__=="__main__":
 main()
