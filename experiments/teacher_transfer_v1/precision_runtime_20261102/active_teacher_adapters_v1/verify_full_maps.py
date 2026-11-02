"""Independent whole-native-output readback for three active teacher sources.

Uses direct byte-string prefix dictionary instead of the producer's trie.
No inference/model weights/C1, no raw corpus/tokens in output.
"""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import build_native_bridges as source_defs
RESIDUAL=16384
EOS0=0
PAD1=1

def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
 return h.hexdigest()

def decoder():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 cps=bs[:]
 for raw in range(256):
  if raw not in bs:
   bs.append(raw)
   cps.append(256+len(cps)-188)
 mapping=dict(zip(map(chr,cps),bs))
 if len(mapping)!=256 or set(mapping.values())!=set(range(256)):
  raise ValueError("Inverse source ByteLevel alphabet not bijective")
 return mapping

def raw(s,d):
 try:return bytes(d[x] for x in s)
 except KeyError:return None

def check():
 ap=argparse.ArgumentParser()
 ap.add_argument("--dir",type=Path,required=True)
 args=ap.parse_args()
 original=args.dir/"ACTIVE_SOURCE_TO_STUDENT_BRIDGE_AGGREGATES_V1.json"
 report=json.loads(original.read_text(encoding="utf8"))
 if report.get("GPU_used") is not False or report.get("teacher_full_logits_scored") is not False:
  raise ValueError("Static mapping report unexpectedly claimed model inference")
 if report.get("source_training_authorized") is not False or report.get("all_EOS_added_controls_remain_residual_until_signed_runtime_policy") is not True:
  raise ValueError("Source role or special control policy drift")
 if set(report["by_teacher"])!=set(source_defs.NATIVE):
  raise ValueError("One active teacher geometry family missing")
 invert=decoder()
 total_verified=0
 summary={}
 for teacher,(teacher_path,teacher_sha,width,ends,_) in source_defs.NATIVE.items():
  if sha(teacher_path)!=teacher_sha:
   raise ValueError("Original tokenizer source hash drift")
  teacher_doc=json.loads(teacher_path.read_text(encoding="utf8"))
  specials={int(x["id"]) for x in teacher_doc["added_tokens"]}
  source_piece={int(idx):raw(piece,invert) for piece,idx in teacher_doc["model"]["vocab"].items()}
  if any(i<0 or i>=width for i in specials|source_piece.keys()):
   raise ValueError("Original source output width insufficient")
  for candidate,(student_path,pin) in source_defs.STUDENTS.items():
   if sha(student_path)!=pin:raise ValueError("Candidate student hash drift")
   std=json.loads(student_path.read_text(encoding="utf8"))
   target_specials={int(x["id"]) for x in std["added_tokens"]}
   if target_specials!={0,1}:raise ValueError("Student specials mutated")
   target_bytes={raw(piece,invert):int(idx) for piece,idx in std["model"]["vocab"].items()
                 if int(idx) not in target_specials}
   if len(target_bytes)!=16382 or None in target_bytes:
    raise ValueError("Student decoded bytes not one-to-one")
   file=args.dir/(teacher+"_to_"+candidate+"_FIRSTHOP_PRIVATE.json")
   receipt=report["by_teacher"][teacher][candidate]
   if sha(file)!=receipt["private_map_SHA256"]:
    raise ValueError("Private source mapping SHA changed")
   obj=json.loads(file.read_text(encoding="utf8"))
   mapping=obj["source_to_student_or_residual"]
   if len(mapping)!=width or obj["source_native_tokenizer_sha256"]!=teacher_sha:
    raise ValueError("Original head width/native SHA changed")
   counts=Counter(mapping)
   if counts[PAD1]!=0 or counts[EOS0]!=0:
    raise ValueError("Unqualified native PAD/EOS mass incorrectly mapped")
   if any(mapping[s]!=RESIDUAL for s in specials):
    raise ValueError("Original native special escaped explicit residual")
   if any(mapping[s]!=RESIDUAL for s in ends):
    raise ValueError("Original candidate answer-EOS was silently assigned")
   for source_id in range(width):
    if source_id in specials:
     continue
    source_string=source_piece.get(source_id)
    if not source_string:
     expected=RESIDUAL
    else:
     expected=RESIDUAL
     # Independent byte-string dictionary oracle, with no trie or
     # dependence on the producer's longest-prefix implementation.
     for k in range(1,len(source_string)+1):
      found=target_bytes.get(source_string[:k])
      if found is not None:
       expected=found
    if mapping[source_id]!=expected:
     raise ValueError("Independent all-ID first-hop mismatch: "+teacher+"/"+candidate)
   zero=sum(counts[i]==0 for i in range(2,16384))
   if zero!=receipt["static_mapping_summary"]["student_ordinary_zero_inbound"]:
    raise ValueError("Student no-inbound count differs")
   if counts[RESIDUAL]!=receipt["static_mapping_summary"]["source_special_and_unknown_residual_ids"]:
    raise ValueError("Source residual count differs")
   for test in receipt["synthetic_full_native_mass_checks"]:
    if (test["student_PAD1_probability"]!=0 or test["student_EOS0_without_policy_probability"]!=0 or
        abs(test["source_sum"]-1)>1e-12 or abs(test["target_sum"]-1)>1e-12):
     raise ValueError("Stored synthetic mass test failed")
   total_verified+=width
   summary.setdefault(teacher,{})[candidate]={
     "width":width,"residual_source_IDs":counts[RESIDUAL],
     "zero_firsthop_student_IDs":zero,
     "ordinary_routed_source_IDs":width-counts[RESIDUAL],
     "all_native_source_ids_rechecked":True}
 if total_verified!=4*(131072+248320+157184):
  raise ValueError("Missing source or student full-head map")
 print("INDEPENDENT_NATIVE_BRIDGE_MAPS_OK",json.dumps({
    "full_native_head_IDs_checked":total_verified,
    "original_aggregate_sha256":sha(original),
    "summary":summary,
    "student_training_authorized":False,
    "GPU_used":False
 },sort_keys=True))

if __name__=="__main__":
 check()
