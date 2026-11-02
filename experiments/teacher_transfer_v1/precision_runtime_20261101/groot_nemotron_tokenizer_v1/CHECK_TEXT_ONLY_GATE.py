"""Conditional ordinary-text ICLR26 merge-prefix gate.

Special tokens are deliberately excluded from this *structural-only* gate.
Production scoring still needs explicit teacher/Ultra EOS/PAD mapping,
probabilistic validation and a trained student. No GPU or model weights.
"""
from pathlib import Path
import json,hashlib,copy
from EXISTING_ICLR26_SUBSET_GATE import bpe_structural_gate
ROOT=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101")
PIN=json.loads((ROOT/"TOKENIZERS_AND_TEMPLATES_V1"/"OFFICIAL_TOKENIZER_SOURCES_V1.json").read_text())
SRC=ROOT/"CUSTOM_16K_TOKENIZERS_V1"
OUT=SRC/"TEXT_ONLY_SUBSET_GATE_V2.json"
MAP={"Groot":"Groot_BF16","Nemotron":"Nemotron_3_5_BF16"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists():raise FileExistsError("gate evidence exists")
 records={}
 for label,key in MAP.items():
  parent=Path(PIN["roots"][key]["dir"])/"tokenizer.json"
  target=SRC/(label.upper()+"_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json")
  p=json.loads(parent.read_text(encoding="utf8"))
  t=json.loads(target.read_text(encoding="utf8"))
  special={"<|endoftext|>","<|pad|>"}
  if len(t.get("added_tokens",[]))!=2 or {
      e["content"] for e in t["added_tokens"]}!=special:raise ValueError("custom student special IDs changed")
  if t["model"]["vocab"].get("<|endoftext|>")!=0 or t["model"]["vocab"].get("<|pad|>")!=1:
   raise ValueError("native Ultra student EOS/PAD changed")
  # For textual BPE subset structural testing, we must strip the target's new
  # control tokens and source's original control tokens. This is NOT an
  # authoritative chat tokenizer, and cannot prove identical EOS semantics.
  p["added_tokens"]=[]
  t["added_tokens"]=[]
  for s in special:del t["model"]["vocab"][s]
  r=bpe_structural_gate(p,t)
  records[label]={
   "teacher_source_tokenizer_sha256":sha(parent),
   "student_candidate_tokenizer_sha256":sha(target),
   "strict_subset_ordinary_text_fast_path_structurally_eligible":r["simple_exact_fast_path_eligible"],
   "merge_prefix":r["target_merges_exact_source_prefix"],
   "normalizer_identical":r["normalizers_identical"],
   "pretokenizer_identical":r["pretokenizers_identical"],
   "ordinary_vocab_subset":r["reduced_token_strings_are_original_subset"],
   "specials_removed_only_for_this_structural_gate":True,
   "real_specials_mismatch":True,
   "actual_model_likelihoods_or_teacher_history_not_tested":True,
   "can_use_paper_as_production_exact_teacher_scoring_now":False,
   "requires_model_specific_teacher_special_EOS_policy":True
  }
  print("TEXT_ONLY_BPE_PREFIX_CHECK",json.dumps({"model":label,**records[label]},sort_keys=True),flush=True)
 if not records["Groot"]["strict_subset_ordinary_text_fast_path_structurally_eligible"]:
  raise ValueError("Groot text-only exact-prefix eligible assumption failed")
 if records["Nemotron"]["strict_subset_ordinary_text_fast_path_structurally_eligible"]:
  raise ValueError("Nemotron unexpectedly passes strict-prefix case")
 result={"schema":"t64-GrootNemotron-ICLR26-ordinary-only-gate-v2",
   "results":records,"text_only_not_full_chat_semantics":True,"GPU_used":False}
 OUT.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf8")
 print("TEXT_ONLY_GATE_RECEIPT_SHA",sha(OUT))
if __name__=="__main__":main()
