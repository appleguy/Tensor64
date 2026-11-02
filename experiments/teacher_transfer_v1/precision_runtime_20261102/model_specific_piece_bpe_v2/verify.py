"""Independent readback of four untrained teacher-native-piece BPE students."""
import argparse,hashlib,json,sys
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"precision_runtime_20261101/ascii16k_constrained_v1"))
import run as helper
PIN="536ba2a8bf6b194d40e6f3aa8da1f2aa60056b560f1abc00d5d1e4945e7f6962"
EXPECTED={
 "Nemotron35":"e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f",
 "Groot19":"10f5e433631a37fbb17a7603e0510bf6501b3981f86400cae6e1e971b43a1f07",
 "Qwen36":"e90e313e6fb02b0859fcd4d3e225af8a271d6549ddfe415c0eb33ba98e4c1030",
 "LingTiny":"b32c53ffd85bfb146c7a8d19d49eacda2c60aa7ff8cf3485dd28525a44fb9f95",
}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for part in iter(lambda:f.read(1<<20),b""):h.update(part)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--dir",type=Path,required=True)
 a=ap.parse_args()
 f=a.dir/"FOUR_ACTIVE_TEACHER_NATIVE_PIECE_BPE_EXPLORATORY_V2.json"
 if sha(f)!=PIN:raise ValueError("Original result SHA changed")
 data=json.loads(f.read_text())
 if (data["student_tokenizer_artifact_SHA256"]!=EXPECTED or
  len(set(EXPECTED.values()))!=4 or data["GPU_used"] is not False or
  data["source_training_authorized"] is not False or
  data["fresh_heldout_certification"] is not False or
  data["trained_student_embeddings_or_head"] is not False or
  data["diagnostic_roles_reused_after_version1"] is not True or
  data["study_design_train_docs"]!=20499 or data["study_design_tune_docs"]!=2331 or
  data["old_frozen_ultra_is_only_historical_comparison"] is not True):
  raise ValueError("Source/status/train/tune/owner directive drift")
 summary={}
 for model,digest in EXPECTED.items():
  p=a.dir/(model+"_NATIVE_PIECE_ASCII16K_UNTRAINED.tokenizer.json")
  if sha(p)!=digest:raise ValueError("Student candidate SHA drift")
  doc=json.loads(p.read_text(encoding="utf8"))
  selected=set(doc["model"]["vocab"])-{helper.EOS,helper.PAD}
  helper.validate_child(doc,doc["model"]["merges"],selected)
  tok=Tokenizer.from_file(str(p))
  if tok.get_vocab_size(with_added_tokens=True)!=16384 or doc.get("normalizer") is not None:
   raise ValueError("Student EOS/PAD/normalizer/width drift")
  for sample in ("Hello \n", "é e\u0301", "東京", "🌲","A\x00B"):
   helper.encode_exact(tok,doc,sample)
  item=data["models"][model]
  profiles=item["two_design_tune_profiles"]
  if set(profiles)!={"bytelevel_no_regex","bytelevel_regex"}:
   raise ValueError("Missing one design variant")
  choice=item["chosen_variant_frozen_before_reused_diagnostics"]
  score=profiles[choice]["predeclared_design_score"]
  if score<max(v["predeclared_design_score"] for v in profiles.values())-1e-8:
   raise ValueError("Not selected on design alone")
  samples=item["training_teacher_native_piece_samples"]
  if samples["replicated_piece_training_examples"]<300000:
   raise ValueError("Too small native piece sample")
  if item["student_trained_weights_or_head"] is not False:
   raise ValueError("Untrained new student misrepresented")
  outcomes=item["REUSED_EXPLORATORY_diagnostics"]
  if {k:v["docs"] for k,v in outcomes.items()}!={"webdomain_diagnostic":1670,"wikipedia_diagnostic":2500,"legacy_713":713}:
   raise ValueError("Reused source panel coverage drift")
  for measurement in outcomes.values():
   if abs(measurement["C_s"]-measurement["Ultra_historical_C_s"]-measurement["C_s_delta_vs_historical"])>1e-12:
    raise ValueError("Delta arithmetic drift")
   if abs(measurement["Ultra_historical_control_tokens"]/measurement["student_tokens"]-
          measurement["compression_ratio_vs_historical"])>1e-12:
    raise ValueError("Compression arithmetic drift")
  summary[model]={"student_sha":digest,"design_profile":choice,"design_score":score,
      "web_Cs_delta_pp":100*outcomes["webdomain_diagnostic"]["C_s_delta_vs_historical"],
      "wiki_Cs_delta_pp":100*outcomes["wikipedia_diagnostic"]["C_s_delta_vs_historical"]}
 print("FOUR_NATIVE_PIECE_BPE_INDEPENDENT_OK",json.dumps({
   "aggregate_sha":sha(f),"four_distinct_students":True,
   "untrained":True,"reused_diagnostics_not_fresh":True,
   "models":summary,"GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
