"""Independent byte-exact verification of optional input embedding donor recipe.

No weight tensors loaded. Original Ultra may be an initialization DONOR only;
never substitute old tokenizer for a selected new student or treat output-head
logits as mathematically equivalent.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ORIGINAL=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_20261030_v3/direct/tokenizer.json")
SELECTED=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/selected_per_teacher_students_v1_run01")
EXPECTED={
 "Nemotron35":"e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f",
 "Groot19":"8c24ad57ada7266a791820ce331179fc3d0a878c3099e053bd8f7de3bb454562",
 "Qwen36":"52f9e8fdf685489f45361764e0852de03b42f384f8e189e0b0274a62fa4abb86",
 "LingTiny":"00ae7fd36781616d4b4bfb5da7aeb1f859e9538e8eaebbc49bba8d2293ab7a62",
}
OLD="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
RESULT="9e54dba49e47485988886c5a2f7c6a6dbb27d3158890db40577826644a40c703"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()
def inv_byte():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 glyphs=bs[:]
 for b in range(256):
  if b not in bs:
   bs.append(b)
   glyphs.append(256+len(glyphs)-188)
 table=dict(zip(map(chr,glyphs),bs))
 assert len(table)==256 and set(table.values())==set(range(256))
 return table
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--dir",type=Path,required=True)
 args=p.parse_args()
 aggregate=args.dir/"FOUR_STUDENT_EMBED_INIT_AGGREGATE_V1.json"
 if sha(aggregate)!=RESULT:raise ValueError("Source original aggregate changed")
 a=json.loads(aggregate.read_text(encoding="utf8"))
 if (a["student_new_output_heads_trained"] or a["old_source_weights_loaded"]
     or a["new_student_training_authorized"] or a["GPU_used"]
     or not a["old_ultra_only_optional_donor"] or a["old_ultra_as_active_student"]):
  raise ValueError("Optional donor incorrectly treated as target model")
 if sha(ORIGINAL)!=OLD:raise ValueError("Original frozen donor tokenizer SHA changed")
 old=json.loads(ORIGINAL.read_text(encoding="utf8"))
 table=inv_byte()
 source_bytes={}
 for glyph,old_id in old["model"]["vocab"].items():
  if old_id in (0,1):continue
  source_bytes[int(old_id)]=bytes(table[c] for c in glyph)
 if len(source_bytes)!=16382:raise ValueError("Donor original source width changed")
 outputs={}
 for model,pin in EXPECTED.items():
  tok=SELECTED/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if sha(tok)!=pin:raise ValueError("Candidate optimized new student SHA changed")
  new=json.loads(tok.read_text(encoding="utf8"))
  targets={int(v):bytes(table[c] for c in glyph) for glyph,v in new["model"]["vocab"].items()
           if int(v) not in (0,1)}
  rec=a["models"][model]
  if rec["student_sha256"]!=pin or rec["new_output_head_trained"] is not False:
   raise ValueError("Optimized student embedding/outhead status drift")
  private=args.dir/(model+"_PRIVATE_EMBED_INIT_RECIPE_V1.json")
  if sha(private)!=rec["private_initializer_sha256"]:
   raise ValueError("Original source recipe changed")
  packet=json.loads(private.read_text(encoding="utf8"))
  if (packet["student_tokenizer_SHA256"]!=pin or
      packet["historical_donor_only_ultra_tokenizer_SHA256"]!=OLD or
      packet["output_head_weight_trained"] or packet["real_embedding_weight_data_read"]):
   raise ValueError("Optional initialization donor mislabeled as trained")
  rows=packet["student_new_ID_to_old_pretrained_ID_sequence"]
  if len(rows)!=16384 or rows[0]!=[0] or rows[1]!=[1]:
   raise ValueError("Student EOS/PAD blueprint malformed")
  tally=Counter()
  for student_id,sequence in enumerate(rows[2:],start=2):
   if not isinstance(sequence,list) or not sequence or any(k not in source_bytes for k in sequence):
    raise ValueError("Unrecognized donor source ordinary token")
   raw=b"".join(source_bytes[k] for k in sequence)
   if raw!=targets[student_id]:
    raise ValueError("Independent byte-concatenation donor row mismatch")
   if len(sequence)==1:tally["exact"]+=1
   else:tally["composed"]+=1
   if len(raw)==1:
    if len(sequence)!=1:raise ValueError("Byte base not exact source donor")
    tally["bases"]+=1
  prior=rec["input_embedding_recipes"]
  if (tally["exact"]!=prior["exact_old_byte_piece_reuse"] or
      tally["composed"]!=prior["composed_new_ordinary_piece"] or tally["bases"]!=256):
   raise ValueError("Aggregate/independent per-row donor recipe disagreement")
  outputs[model]={"exact":tally["exact"],"composed":tally["composed"],
                  "byte_bases":tally["bases"],"student_sha256":pin}
 if set(a["models"])!=set(EXPECTED):
  raise ValueError("Not exactly 4 optional new student initializers")
 print("FOUR_OPTIONAL_STUDENT_INIT_BLUEPRINTS_INDEPENDENT_OK",json.dumps({
  "aggregate_sha256":sha(aggregate),"models":outputs,
  "new_student_weights_trained":False,"frozen_ultra_only_optional_donor":True,
  "student_training_rights_promoted":False,"GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
