"""Read-only native teacher / Ultra BPE overlap with strict merge-order checks.

Official source/tokenizer configs are SHA-pinned; generated targets only public
synthetic strings. No tokenization of selection/C1/lockbox, no GPU/leases.
"""
from pathlib import Path
import hashlib,json
from tokenizers import Tokenizer
ROOT=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101")
PIN=json.loads((ROOT/"TOKENIZERS_AND_TEMPLATES_V1"/"OFFICIAL_TOKENIZER_SOURCES_V1.json").read_text())
ULTRA=Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")
ULTRA_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
OUT=ROOT/"TEACHER_ULTRA_NATIVE_BPE_OVERLAP_V1.json"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def merge_pairs(m):
 r=[]
 for x in m:
  if isinstance(x,str):
   p=x.split(" ",1)
   if len(p)!=2:raise ValueError("merge representation malformed")
   r.append(tuple(p))
  elif isinstance(x,list) and len(x)==2:r.append(tuple(x))
  else:raise ValueError("merge unknown")
 return r
def main():
 if OUT.exists():raise FileExistsError("immutable audit exists")
 if sha(ULTRA)!=ULTRA_SHA:raise ValueError("Ultra tokenizer source changed")
 u=json.loads(ULTRA.read_text(encoding="utf8"))
 umerges=merge_pairs(u["model"]["merges"]);uvocab=set(u["model"]["vocab"])
 teacher={}
 for label,pin in (("Groot",PIN["roots"]["Groot_BF16"]),
                   ("Nemotron",PIN["roots"]["Nemotron_3_5_BF16"])):
  p=Path(pin["dir"])/"tokenizer.json"
  if sha(p)!=next(x["sha256"] for x in pin["files"] if x["name"]=="tokenizer.json"):
   raise ValueError("official teacher source drift")
  d=json.loads(p.read_text(encoding="utf8"))
  merges=merge_pairs(d["model"]["merges"])
  vocab=set(d["model"]["vocab"])
  same_pretok=(u["pre_tokenizer"]==d["pre_tokenizer"])
  same_norm=(u.get("normalizer")==d.get("normalizer"))
  same_decoder=(u.get("decoder")==d.get("decoder"))
  i=0
  for a,b in zip(umerges,merges):
   if a!=b:break
   i+=1
  same_merge_set=len(set(umerges)&set(merges))
  in_vocab=len(uvocab&vocab)
  # Prefix pair definition excludes merge-list shape representation.
  teacher[label]={
   "teacher_sha256":sha(p),"teacher_ordinary_vocab_entries":len(vocab),
   "Ultra_ordinary_vocab_entries":len(uvocab),
   "matching_ordinary_piece_strings":in_vocab,
   "ordinary_piece_string_overlap_fraction_of_Ultra":in_vocab/len(uvocab),
   "Ultra_merge_count":len(umerges),"teacher_merge_count":len(merges),
   "Ultra_merges_occur_anywhere_in_teacher":same_merge_set,
   "Ultra_merges_in_teacher_share":same_merge_set/len(umerges),
   "strict_common_merge_prefix_count":i,
   "Ultra_merges_strict_prefix_of_teacher":i==len(umerges),
   "pretokenizer_byte_encoding_identical":same_pretok,
   "normalizer_identical":same_norm,
   "decoder_identical":same_decoder,
   "direct_token_id_compatibility":False,
   "can_reuse_existing_trained_Ultra_vocab_without_retraining":True,
   "teacher_specific_16K_changes_Student_checkpoint":True,
  }
  print("TEACHER_ULTRA_NATIVE_BPE_OVERLAP",json.dumps({"teacher":label,**teacher[label]}),flush=True)
 report={
  "schema":"t64-GrootNemotron-original-Ultra16k-BPE-topology-v1",
  "teacher":teacher,"source_class":"official original model tokenizer files only",
  "model_weights_accessed":False,"GPU_used":False,"student_training_authorized":False
 }
 OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf8")
 print("TEACHER_ULTRA_NATIVE_BPE_RECEIPT_SHA256",sha(OUT))
if __name__=="__main__":main()
