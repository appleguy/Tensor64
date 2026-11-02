"""Optional four-student new-embedding initialization recipe; no weights/GPU.

Exact old native Ultra byte rows reused only if same decoded byte string.
Otherwise record verified old-token piece decomposition. Output HEAD is never
treated as reconstructable by averaging old logits, needs new training.
"""
import argparse,hashlib,json,os,sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"precision_runtime_20261101/ascii16k_constrained_v1"))
import run as byte
PVT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
BASE=PVT/"distillation_tokenizer_20261022"
SELECT=BASE/"selected_per_teacher_students_v1_run01"
ULTRA=PVT/"ultra16k_native_20261030_v3/direct/tokenizer.json"
ULTRA_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
SCOPE_SHA="0519ae42d44dee7bbd27ce1b9058bac01428ad93d1896a1c9887e8290fccdf59"
MODELS=("Nemotron35","Groot19","Qwen36","LingTiny")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists():raise FileExistsError("Optional initialization output is create-only")
 if sha(ULTRA)!=ULTRA_SHA:raise ValueError("Historical donor tokenizer changed")
 ref=SELECT/"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json"
 if sha(ref)!=SCOPE_SHA:raise ValueError("Four chosen student identities changed")
 registry=json.loads(ref.read_text())
 old=json.loads(ULTRA.read_text(encoding="utf8"))
 tok=Tokenizer.from_file(str(ULTRA))
 old_by_bytes={}
 for glyph,idx in old["model"]["vocab"].items():
  if idx in (0,1):continue
  raw=byte.piece_bytes(glyph)
  if raw is None or raw in old_by_bytes:
   raise ValueError("Source pretrained student ByteLevel tokens ambiguous")
  old_by_bytes[raw]=int(idx)
 if len(old_by_bytes)!=16382:
  raise ValueError("Wrong donor original ordinary vocabulary")
 umask=os.umask(0o077)
 try:a.out.mkdir(parents=True,mode=0o700)
 finally:os.umask(umask)
 results={}
 for model in MODELS:
  source=SELECT/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if sha(source)!=registry["selected"][model]["source_candidate_sha256"]:
   raise ValueError("Selected student source SHA changed")
  new=json.loads(source.read_text(encoding="utf8"))
  byte.validate_child(new,new["model"]["merges"],
      set(new["model"]["vocab"])-{byte.EOS,byte.PAD})
  mapping=[None]*16384
  counts=Counter()
  mapping[0]=[0];mapping[1]=[1]
  for glyph,nid in new["model"]["vocab"].items():
   if nid<=1:continue
   piece=byte.piece_bytes(glyph)
   if not piece:raise ValueError("Optimized student non-byte piece")
   if piece in old_by_bytes:
    source_ids=[old_by_bytes[piece]]
    counts["exact_old_byte_piece_reuse"]+=1
    if len(piece)==1:counts["base_single_byte_exact"]+=1
    if source_ids[0]==nid:counts["same_numerical_row_id"]+=1
   else:
    if not piece.isascii():
     raise ValueError("Only base raw-byte entries may be high-bit")
    text=piece.decode("ascii")
    emission=tok.encode(text,add_special_tokens=False)
    source_ids=emission.ids
    if not source_ids or any(i in (0,1) for i in source_ids):
     raise ValueError("Original donor emitted source special")
    if b"".join(byte.piece_bytes(tok.id_to_token(i)) for i in source_ids)!=piece:
     raise ValueError("Old donor pieces do not reconstruct new student token bytes")
    counts["composed_new_ordinary_piece"]+=1
    counts["total_old_components_for_compositions"]+=len(source_ids)
    counts["maximum_composition_length"]=max(counts["maximum_composition_length"],len(source_ids))
   mapping[nid]=source_ids
  if any(v is None for v in mapping) or counts["base_single_byte_exact"]!=256:
   raise ValueError("Missing student vocab row or one-byte donor")
  if counts["exact_old_byte_piece_reuse"]+counts["composed_new_ordinary_piece"]!=16382:
   raise ValueError("New ordinary tokens missing initializer recipe")
  private=a.out/(model+"_PRIVATE_EMBED_INIT_RECIPE_V1.json")
  with private.open("x",encoding="utf8") as f:
   json.dump({
      "schema":"teacher-specific-ASCII16K-embedding-input-initializer-recipe",
      "student_model":model,"student_tokenizer_SHA256":sha(source),
      "historical_donor_only_ultra_tokenizer_SHA256":ULTRA_SHA,
      "student_new_ID_to_old_pretrained_ID_sequence":mapping,
      "output_head_weight_trained":False,
      "real_embedding_weight_data_read":False},f,separators=(",",":"),sort_keys=True)
   f.write("\n")
  if len(json.loads(private.read_text())["student_new_ID_to_old_pretrained_ID_sequence"])!=16384:
   raise IOError("Private candidate initializer readback changed")
  results[model]={"student_sha256":sha(source),
      "private_initializer_sha256":sha(private),
      "input_embedding_recipes":dict(counts),
      "new_output_head_trained":False}
  print("EMBED_INIT_BLUEPRINT_OK",json.dumps({"model":model,
       "exact":counts["exact_old_byte_piece_reuse"],
       "composed":counts["composed_new_ordinary_piece"],
       "base_byte_exact":counts["base_single_byte_exact"],
       "new_output_head_trained":False},sort_keys=True),flush=True)
 report={
    "schema":"four-teacher-specific-new-student-tokenizer-optional-embedding-initializers-v1",
    "selected_source_SHA256":SCOPE_SHA,
    "old_ultra_only_optional_donor":True,
    "old_ultra_as_active_student":False,
    "student_new_output_heads_trained":False,
    "old_source_weights_loaded":False,
    "new_student_training_authorized":False,
    "GPU_used":False,
    "models":results,
    "method":"exact match old raw byte token else verified old source piece composition; input ONLY",
    "output_head_warning":"Old output logits cannot be averaged into exact new-token probabilities; must train new output head",
    "retention_until":"2026-11-30"}
 out=a.out/"FOUR_STUDENT_EMBED_INIT_AGGREGATE_V1.json"
 with out.open("x",encoding="utf8") as f:
  json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
 if json.loads(out.read_text(encoding="utf8"))!=report:raise IOError("Aggregate readback drift")
 print("FOUR_STUDENT_EMBED_INIT_COMPLETE",json.dumps({
    "aggregate_sha256":sha(out),
    "source_still_frozen_control_only":True,"new_student_heads_untrained":True,
    "GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
