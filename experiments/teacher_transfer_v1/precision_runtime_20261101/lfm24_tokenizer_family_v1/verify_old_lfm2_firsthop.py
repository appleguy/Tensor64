"""Independent readback and prefix-longest verification of old LFM2 mapper.

No model forward, no GPU, no private source text.
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path

SRC=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/LFM2_24B_OLDER.tokenizer.json")
TARGET=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_20261030_v3/direct/tokenizer.json")
PINS={SRC:"2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da",
      TARGET:"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"}
EXPECTED_MAP="ebcf4772daf340c6f1715fdd2fa6804625d4ab4a913b233c68ab474fe12a2ec4"
EXPECTED_AGG="d19c4fa91a36212e868b90141cbebf00ea051790ef19e64230e11dbf8cda7bab"

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for part in iter(lambda:f.read(1<<20),b""):h.update(part)
 return h.hexdigest()

def inverse_bytelevel():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 cs=bs[:]
 for x in range(256):
  if x not in bs:
   bs.append(x)
   cs.append(256+len(cs)-188)
 return dict(zip(map(chr,cs),bs))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--dir",type=Path,required=True)
 a=ap.parse_args()
 for p,h in PINS.items():
  if sha(p)!=h:raise ValueError("Source original mutated")
 mp_path=a.dir/"OLD_LFM2_TO_ULTRA_FIRSTHOP_MAP_V1.json"
 agg_path=a.dir/"OLD_LFM2_FIRSTHOP_AGGREGATE_V1.json"
 if sha(mp_path)!=EXPECTED_MAP or sha(agg_path)!=EXPECTED_AGG:
  raise ValueError("Immutable output receipt changed")
 doc=json.loads(mp_path.read_text(encoding="utf8"))
 agg=json.loads(agg_path.read_text(encoding="utf8"))
 if agg["firsthop_mapping_sha256"]!=EXPECTED_MAP or doc["GPU_used"] or doc["source_training_authorized"]:
  raise ValueError("Project source/scoring-only contract broken")
 source=json.loads(SRC.read_text(encoding="utf8"))
 student=json.loads(TARGET.read_text(encoding="utf8"))
 decoder=inverse_bytelevel()
 specials={int(x["id"]) for x in source["added_tokens"]}
 target_specials={int(x["id"]) for x in student["added_tokens"]}
 if target_specials!={0,1} or len(specials)!=509:
  raise ValueError("Special IDs unexpected")
 vals=doc["source_to_student_or_residual"]
 if len(vals)!=65536 or vals[7]!=0 or vals[0]!=16384 or vals[1]!=16384 or 1 in vals:
  raise ValueError("EOS/PAD or source width invalid")
 tbytes={int(i):bytes(decoder[c] for c in s) for s,i in student["model"]["vocab"].items()
         if int(i) not in target_specials}
 reverse={val:i for i,val in tbytes.items()}
 if len(reverse)!=len(tbytes) or len(tbytes)!=16382:
  raise ValueError("Target byte identity mismatch")
 ids=set(source["model"]["vocab"].values())
 counts=Counter()
 for s,teacher_id in source["model"]["vocab"].items():
  if teacher_id in specials:
   continue
  raw=bytes(decoder[c] for c in s)
  actual=vals[teacher_id]
  if actual not in tbytes:
   raise ValueError("Original ByteLevel ordinary token maps to residual or special")
  chosen=tbytes[actual]
  if not raw.startswith(chosen):
   raise ValueError("Wrong byte prefix under independent decoder")
  # Independent maximal-prefix oracle uses byte-string dictionary instead
  # of the producer's trie, applied to every native ordinary token.
  longest=None
  for n in range(1,len(raw)+1):
   prev=reverse.get(raw[:n])
   if prev is not None:
    longest=prev
  if actual!=longest:
   raise ValueError("Not longest Ultra student byte prefix")
  counts["equal" if len(chosen)==len(raw) else "teacher_longer"]+=1
 for sid in specials:
  if sid==7:
   if vals[sid]!=0:raise ValueError("EOS output not sent to Ultra EOS0")
  elif vals[sid]!=16384:
   raise ValueError("Native added special escaped residual")
 expected_orphans=len(set(range(65536))-ids-specials)
 if expected_orphans!=1134:
  raise ValueError("Original source output padding count changed")
 if sum(x==16384 for x in vals)!=1642 or agg["counts"]["zero_inbound_student_ordinary_ids"]!=123:
  raise ValueError("Total residual or zero-inbound Ultra count changed")
 if counts["equal"]!=16231 or counts["teacher_longer"]!=47662:
  raise ValueError("Independent prefix-type partition disagrees")
 if not (agg["counts"]["legacy_source_docs_checked"]==713 and
         agg["counts"]["legacy_source_tokens_checked"]==147072 and
         agg["counts"]["legacy_source_exact_student_piece_token_occurrences"]==137003):
  raise ValueError("713 native emission denominator changed")
 print("OLDER_LFM2_FIRSTHOP_INDEPENDENT_OK",json.dumps({
    "mapping_sha256":sha(mp_path),
    "aggregate_sha256":sha(agg_path),
    "original_ordinary_mapped":sum(counts.values()),
    "equal_source_pieces":counts["equal"],
    "teacher_longer_pieces":counts["teacher_longer"],
    "residual_ids":1642,
    "no_inbound_ultra_ordinary":123,
    "model_weights_loaded":False,
    "student_training_authorized":False},sort_keys=True))
if __name__=="__main__":
 main()
