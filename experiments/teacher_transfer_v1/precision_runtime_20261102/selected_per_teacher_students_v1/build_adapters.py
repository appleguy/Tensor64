"""CPU-only four native teacher-head -> individually optimized student first-hop.

Source special/unknown IDs remain explicit residual, never student PAD/EOS.
No teacher forward, model weights, C1 or student training.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"active_teacher_adapters_v1"))
import build_native_bridges as reference

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
STUDENTS=ROOT/"selected_per_teacher_students_v1_run01"
PIN="0519ae42d44dee7bbd27ce1b9058bac01428ad93d1896a1c9887e8290fccdf59"
SOURCES={
 "Nemotron35":"Nemotron",
 "Groot19":"QwenGroot",
 "Qwen36":"QwenGroot",
 "LingTiny":"Ling",
}
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--out",required=True,type=Path)
 args=ap.parse_args()
 if args.out.exists():raise FileExistsError("Source mapping output create-only")
 aggregate=STUDENTS/"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json"
 if sha(aggregate)!=PIN:raise ValueError("Four original student selection receipt changed")
 selected=json.loads(aggregate.read_text())["selected"]
 if set(selected)!=set(SOURCES) or len({v["source_candidate_sha256"] for v in selected.values()})!=4:
  raise ValueError("Four individual new student tokenizers absent")
 student={}
 for model in SOURCES:
  p=STUDENTS/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if sha(p)!=selected[model]["source_candidate_sha256"]:
   raise ValueError("Selected new student SHA mismatch: "+model)
  student[model]=(Tokenizer.from_file(str(p)),json.loads(p.read_text(encoding="utf8")))
  doc=student[model][1]
  chosen=set(doc["model"]["vocab"])-{reference.helper.EOS,reference.helper.PAD}
  reference.helper.validate_child(doc,doc["model"]["merges"],chosen)
 old_umask=os.umask(0o077)
 try:args.out.mkdir(parents=True,mode=0o700)
 finally:os.umask(old_umask)
 legacy=reference.LEGACY
 if sha(legacy)!=reference.LEGACY_PIN:raise ValueError("Original ASCII panel changed")
 texts=[json.loads(line)["text"] for line in legacy.read_text(encoding="utf8").splitlines() if line.strip()]
 if len(texts)!=713 or any(not x.isascii() for x in texts):
  raise ValueError("Legacy byte study drift")
 outcomes={}
 for model,family in SOURCES.items():
  path,pin,width,stops,display=reference.NATIVE[family]
  if sha(path)!=pin:raise ValueError("Native original teacher token source changed")
  original_doc=json.loads(path.read_text(encoding="utf8"))
  original_tok=Tokenizer.from_file(str(path))
  student_tok,doc=student[model]
  trie=reference.trie_for(doc)
  mapping,counts=reference.build(original_doc,trie,width,stops)
  mass=reference.synthetic_mass(mapping,width,stops)
  if mapping[stops[0]]!=16384 or counts["student_PAD1_incoming_ids"]!=0:
   raise ValueError("Native special residual mapping failed")
  parsed={int(idx):reference.helper.piece_bytes(s) for s,idx in doc["model"]["vocab"].items()}
  source_controls={int(x["id"]) for x in original_doc["added_tokens"]}
  emitted=0
  for source_text in texts:
   pieces=reference.helper.encode_exact(original_tok,original_doc,source_text)
   native_ids=original_tok.encode(source_text,add_special_tokens=False).ids
   if len(native_ids)!=len(pieces):raise ValueError("Native emission identity mismatch")
   reference.helper.encode_exact(student_tok,doc,source_text)
   for native_id,raw in zip(native_ids,pieces):
    target=mapping[native_id]
    if native_id in source_controls or target>=16384:
     raise ValueError("Legacy original ordinary source emitted special or residual")
    if not raw.startswith(parsed[target]):
     raise ValueError("Student optimized first-hop prefix inconsistent")
    emitted+=1
  rec={
   "schema":"tensor64-model-specific-source-head-to-optimized-ASCII16K-firsthop-v1",
   "model":model,"native_source_family":family,
   "native_tokenizer_sha256":pin,
   "optimized_student_tokenizer_sha256":selected[model]["source_candidate_sha256"],
   "native_output_width":width,"student_output_width":16384,
   "source_candidate_stop_ids":stops,
   "source_added_and_unknown_keep_explicit_residual":True,
   "source_output_to_student_or_residual":mapping,
   "firsthop_only_not_exact_multitoken":True,
   "new_student_head_trained":False,"real_teacher_logits_used":False,"GPU_used":False}
  outfile=args.out/(model+"_PRIVATE_NATIVE_HEAD_MAP_V1.json")
  with outfile.open("x",encoding="utf8") as f:
   json.dump(rec,f,sort_keys=True,separators=(",",":"));f.write("\n")
  if json.loads(outfile.read_text(encoding="utf8"))["source_output_to_student_or_residual"]!=mapping:
   raise IOError("Mapped source native ID readback changed")
  outcomes[model]={
   "native_original_output_head":width,
   "source_tokenizer_SHA256":pin,
   "selected_student_SHA256":selected[model]["source_candidate_sha256"],
   "private_native_head_map_SHA256":sha(outfile),
   "source_special_unknown_output_IDs_into_residual":counts["source_special_and_unknown_residual_ids"],
   "ordinary_student_IDs_with_no_firsthop":counts["student_ordinary_zero_inbound"],
   "source_ordinary_IDs_routed":width-counts["source_special_and_unknown_residual_ids"],
   "legacy_reconstructed_source_pieces":emitted,
   "synthetic_full_native_mass":mass,
   "source_possible_stop_ids":stops,
   "source_stop_semantics_not_approved":True}
  print("ADAPTER_MODEL_OK",json.dumps({"model":model,
    "width":width,"student_zero_firsthop":counts["student_ordinary_zero_inbound"],
    "source_special_orphans":counts["source_special_and_unknown_residual_ids"],
    "private_map_sha256":sha(outfile)},sort_keys=True),flush=True)
 out={
  "schema":"tensor64-four-selected-students-individual-source-head-static-adapters-v1",
  "selected_portfolio_sha256":PIN,
  "full_source_output_IDs_checked":sum(x["native_original_output_head"] for x in outcomes.values()),
  "source_scope":"ORIGINAL_713_ASCII_RESEARCH_ONLY",
  "source_training_authorized":False,
  "new_student_head_trained":False,
  "real_model_logits_used":False,"GPU_used":False,
  "original_teacher_source_weights_loaded":False,
  "model_maps":outcomes,
  "mass_checks":"Full synthetic native output head, normalizer/stop specials residual, zero student PAD1",
  "warning":"First-hop ordinary byte prefix is not exact canonical arbitrary student-token probability",
  "retention_until":"2026-11-30"}
 target=args.out/"FOUR_SELECTED_MODEL_NATIVE_ADAPTER_AGGREGATE_V1.json"
 with target.open("x",encoding="utf8") as f:
  json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 if json.loads(target.read_text(encoding="utf8"))!=out:
  raise IOError("Source aggregate readback changed")
 print("FOUR_SELECTED_STUDENT_ADAPTERS_OK",json.dumps({
    "aggregate_sha256":sha(target),
    "full_source_output_IDs_checked":out["full_source_output_IDs_checked"],
    "models":list(outcomes),"GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
