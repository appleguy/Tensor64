"""Independent full-native-head static mapping oracle for four new students."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"active_teacher_adapters_v1"))
import build_native_bridges as ref
EXPECTED="b182e7a077b495cbf8286672ca4dcebb79a6457ac6ab5775a2beac8be24b7f09"
BASE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
SELECTED=BASE/"selected_per_teacher_students_v1_run01"
FAMILIES={"Nemotron35":"Nemotron","Groot19":"QwenGroot",
          "Qwen36":"QwenGroot","LingTiny":"Ling"}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def byte_inv():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 cps=bs[:]
 for x in range(256):
  if x not in bs:
   bs.append(x);cps.append(256+len(cps)-188)
 return dict(zip(map(chr,cps),bs))
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--dir",type=Path,required=True)
 a=parser.parse_args()
 p=a.dir/"FOUR_SELECTED_MODEL_NATIVE_ADAPTER_AGGREGATE_V1.json"
 if sha(p)!=EXPECTED:raise ValueError("Original whole-head mapping receipt SHA drift")
 record=json.loads(p.read_text(encoding="utf8"))
 if (record["full_source_output_IDs_checked"]!=784896 or
     record["GPU_used"] is not False or
     record["real_model_logits_used"] is not False or
     record["new_student_head_trained"] is not False or
     record["source_training_authorized"] is not False or
     set(record["model_maps"])!=set(FAMILIES)):
  raise ValueError("Teacher native adapter evidence scope changed")
 inv=byte_inv()
 results={}
 for model,family in FAMILIES.items():
  src_path,src_hash,width,stops,_=ref.NATIVE[family]
  if sha(src_path)!=src_hash:raise ValueError("Source original teacher SHA drift")
  original=json.loads(src_path.read_text(encoding="utf8"))
  specials={int(x["id"]) for x in original["added_tokens"]}
  native_vocab={int(i):s for s,i in original["model"]["vocab"].items()}
  entry=record["model_maps"][model]
  target=SELECTED/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if sha(target)!=entry["selected_student_SHA256"]:
   raise ValueError("New selected student tokenizer source changed")
  child=json.loads(target.read_text(encoding="utf8"))
  ref.helper.validate_child(child,child["model"]["merges"],
     set(child["model"]["vocab"])-{ref.helper.EOS,ref.helper.PAD})
  student_bytes={bytes(inv[c] for c in glyph):int(idx)
                 for glyph,idx in child["model"]["vocab"].items() if idx not in (0,1)}
  if len(student_bytes)!=16382:
   raise ValueError("Optimized student vocab raw bytes not one-to-one")
  file=a.dir/(model+"_PRIVATE_NATIVE_HEAD_MAP_V1.json")
  if sha(file)!=entry["private_native_head_map_SHA256"]:
   raise ValueError("Private first-hop map SHA drift")
  mappings=json.loads(file.read_text(encoding="utf8"))["source_output_to_student_or_residual"]
  if len(mappings)!=width:raise ValueError("Full native source head not accounted")
  cnt=Counter(mappings)
  if cnt[1]!=0 or cnt[0]!=0 or cnt[16384]!=entry["source_special_unknown_output_IDs_into_residual"]:
   raise ValueError("Source PAD/EOS/residual changed")
  for stop in stops:
   if mappings[stop]!=16384:raise ValueError("Native answer stop cannot auto-map")
  for source_id in range(width):
   if source_id in specials:
    oracle=16384
   else:
    glyph=native_vocab.get(source_id)
    if glyph is None:
     oracle=16384
    else:
     try:raw=bytes(inv[c] for c in glyph)
     except KeyError:raw=b""
     oracle=16384
     for i in range(1,len(raw)+1):
      if raw[:i] in student_bytes:oracle=student_bytes[raw[:i]]
   if mappings[source_id]!=oracle:
    raise ValueError("Independent longest-ByteLevel-prefix source ID mismatch")
  zero=sum(cnt[i]==0 for i in range(2,16384))
  if zero!=entry["ordinary_student_IDs_with_no_firsthop"]:
   raise ValueError("No-inbound student token count drift")
  for row in entry["synthetic_full_native_mass"]:
   if (abs(row["source_sum"]-1)>1e-11 or
       abs(row["target_sum"]-1)>1e-11 or
       row["student_PAD1_probability"]!=0 or
       row["student_EOS0_without_policy_probability"]!=0):
    raise ValueError("Synthetic full-head probability mass check failed")
  results[model]={"native_full_head":width,"residual_source_ids":cnt[16384],
                  "student_ordinary_no_firsthop":zero}
 print("FOUR_OPTIMIZED_STUDENTS_NATIVE_ADAPTERS_INDEPENDENT_OK",json.dumps({
    "aggregate_sha256":sha(p),"native_output_IDs_checked":784896,
    "models":results,"untrained_student_head":True,"GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
