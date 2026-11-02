"""Independent dependency-free readback of bounded Qwen synthetic scoring.

No model loads, source text or Qwen inference.
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path

EXPECTED_CATEGORIES={
 "truncate","duplicate","bad_prob","positive","valid_native_head",
 "masked_output_full_renormalization","PAD_injected_mapping_rejected",
 "EOS_injected_mapping_rejected","duplicate_source_rejected",
 "bad_source_role_rejected","original_11_then_reset_positive_control",
 "bounded_success_16_rows_4_sessions","overwrite_refused",
 "failed_11_partial_unaccepted","full_248320_class_memory_and_parser",
}

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def read(p):
 return json.loads(p.read_text(encoding="utf8"))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--dir",required=True,type=Path)
 a=ap.parse_args()
 report=a.dir/"MOCK_TRANSPORT_TEST_REPORT.json"
 receipt=read(report)
 if (receipt["GPU_used"] or receipt["actual_qwen_scoring_done"] or
     receipt["source_scope"]!="SYNTHETIC_ONLY" or receipt["passed"]!=15 or
     set(receipt["cases"])!=EXPECTED_CATEGORIES or
     any(n!=1 for n in receipt["cases"].values()) or
     receipt["full_real_vocab_class_count"]!=248320):
  raise ValueError("Synthetic 15-case acceptance/provenance drift")
 accepted_dir=a.dir/"bounded_success"
 failed_dir=a.dir/"bounded_failed_partial"
 accepted=accepted_dir/"ACCEPTED_FULL_BATCH.json"
 failure=failed_dir/"FAILED_UNACCEPTED.json"
 if sha(accepted)!=receipt["bounded_success_receipt_sha256"] or sha(failure)!=receipt["partial_failure_receipt_sha256"]:
  raise ValueError("Full/failed receipt cryptographic evidence mismatch")
 acc=read(accepted);bad=read(failure)
 if (acc["count"]!=16 or acc["expected_rows"]!=16 or acc["server_cycles"]!=4 or
     acc["max_rows_per_server"]!=4 or acc["source_role"]!="SCORING_ONLY_NOT_STUDENT_TRAINING" or
     acc["native_full_logits_width"]!=32 or
     acc["Qwen_original_answer_EOS"]!=30):
  raise ValueError("Accepted mock batch missing strict controls")
 if (bad["complete_rows"]!=11 or bad["expected_rows"]!=16 or bad["accepted"] is not False or
     bad["exception_type"]!="ConnectionResetError"):
  raise ValueError("Injected interruption did not preserve 11 unaccepted rows")
 if ((accepted_dir/"FAILED_UNACCEPTED.json").exists() or
     (failed_dir/"ACCEPTED_FULL_BATCH.json").exists()):
  raise ValueError("Acceptance marker exists on wrong path")
 ok_rows=(accepted_dir/"PARTIAL_ROWS.jsonl")
 bad_rows=(failed_dir/"PARTIAL_ROWS.jsonl")
 if sha(ok_rows)!=acc["source_rows_sha256"] or sha(bad_rows)!=bad["partial_sha256"]:
  raise ValueError("Source hashes mismatch persisted rows")
 success=[json.loads(x) for x in ok_rows.read_text(encoding="utf8").splitlines() if x.strip()]
 partial=[json.loads(x) for x in bad_rows.read_text(encoding="utf8").splitlines() if x.strip()]
 if len(success)!=16 or len(partial)!=11:
  raise ValueError("Wrong persisted row counts")
 cycles=Counter()
 for i,row in enumerate(success):
  if (row["row_index"]!=i or row["source_role"]!="synthetic" or
      row["full_head"]["Ultra_PAD1_mass"]!=0 or
      abs(row["full_head"]["projected_mass"]-1)>1e-12):
   raise ValueError("Source row ordering/source role or mass violation")
  cycles[row["server_cycle"]]+=1
 if cycles!={0:4,1:4,2:4,3:4}:
  raise ValueError("Four-server lifecycle not actually enforced")
 if any(row["row_index"]!=i for i,row in enumerate(partial)):
  raise ValueError("Interrupted original source rows reordered")
 print("QWEN_BOUNDED_MOCK_INDEPENDENT_OK",json.dumps({
   "report_sha256":sha(report),"accepted_rows":16,"interrupted_partial_rows":11,
   "lifecycle_rows":dict(cycles),"tests_passed":15,
   "synthetic_only_no_inference":True},sort_keys=True))
if __name__=="__main__":main()
