"""GGUF v3 embedded original token strings/merge order versus pinned HF BPE.

Read HEADER ONLY. No tensors, model inference, GPU or user/source text.
Compare real native numeric source token identities including AddedToken
overlap, not only raw vocab glyph presence.
"""
from __future__ import annotations

import hashlib,json,struct
from pathlib import Path
from collections import Counter

PRIVATE=Path(r"N:\Tensor64-Private\working\training_panel\distillation_tokenizer_20261022\lfm24_teacher_public_tokenizers_v1\LFM2_24B_OLDER.tokenizer.json")
# N: may be inaccessible from native WRX. To preserve source role and avoid a
# private mount dependency, use the previously source-pinned PUBLIC official
# original copied to WRX only when the hash matches. Do not infer substitute.
STAGED_ORIGINAL=Path(r"F:\Tensor64-TeacherEval\ORIGINAL_LFM2_24B_TOKENIZER_AUDIT\LFM2_24B_OLDER.tokenizer.json")
GGUF_ROOT=Path(r"F:\Tensor64-TeacherModels\LFM2-24B-A2B-OLD-OFFICIAL-Q4_K_M-6247d03b")
MODEL=GGUF_ROOT/"LFM2-24B-A2B-Q4_K_M.gguf"
RECEIPT=GGUF_ROOT/"VERIFIED_PUBLIC_SOURCE.json"
HEADER=GGUF_ROOT/"GGUF_HEADER_METADATA_V1.json"
SOURCE_SHA="2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da"
GGUF_SHA="eb4d2d4d4e61b795726c2f526c4434ca6bc725ad7a783691b58681f025cf58f2"
RECEIPT_SHA="392c047c28622e03381ae59cfb0e3a892027c0437ecc96e2c4e3d0fbe99b32ea"
HEADER_SHA="2c9da0a550017f44215dadd690c31e51ead440946c802a1ded6c71e2a8d85401"
OUT=GGUF_ROOT/"GGUF_TOKENIZER_ID_PARITY_V1.json"

PRIMS={
 0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),
 5:("<i",4),6:("<f",4),7:("<B",1),10:("<Q",8),11:("<q",8),12:("<d",8)
}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def rd(f,n):
 b=f.read(n)
 if len(b)!=n:raise EOFError("Incomplete GGUF source header")
 return b

def u32(f):return struct.unpack("<I",rd(f,4))[0]
def u64(f):return struct.unpack("<Q",rd(f,8))[0]

def st(f):
 n=u64(f)
 if n>(1<<22):raise ValueError("GGUF metadata string exceeded 4MiB")
 return rd(f,n).decode("utf8")

def skip_value(f,kind):
 if kind in PRIMS:
  f.seek(PRIMS[kind][1],1);return
 if kind==8:
  _=st(f);return
 if kind==9:
  primitive=u32(f);count=u64(f)
  if count>10_000_000:raise ValueError("Array too large")
  if primitive in PRIMS:
   f.seek(PRIMS[primitive][1]*count,1)
  elif primitive==8:
   for _ in range(count):
    n=u64(f)
    if n>1<<22:raise ValueError("GGUF member too large")
    f.seek(n,1)
  else:raise ValueError("Unhandled source GGUF array type")
  return
 raise ValueError("Unhandled source GGUF field type")

def original_sources():
 if not STAGED_ORIGINAL.exists() or sha(STAGED_ORIGINAL)!=SOURCE_SHA:
  raise ValueError("Official original tokenizer has not been pinned to WRX")
 if sha(RECEIPT)!=RECEIPT_SHA or sha(HEADER)!=HEADER_SHA:
  raise ValueError("Official GGUF metadata/source receipt changed")
 if MODEL.stat().st_size!=14415473952:
  raise ValueError("Original model file length changed")
 doc=json.loads(STAGED_ORIGINAL.read_text(encoding="utf8"))
 models={int(idx):piece for piece,idx in doc["model"]["vocab"].items()}
 added={int(item["id"]):item["content"] for item in doc["added_tokens"]}
 if (len(models)!=64400 or len(added)!=509 or len(set(models)&set(added))!=507
     or len(set(models)|set(added))!=64402):
  raise ValueError("Unexpected HF source original token identity")
 combined={**models,**added}
 return combined,added,doc["model"]["merges"]

def main():
 if OUT.exists():raise FileExistsError("Create-only GGUF token compatibility receipt")
 tokens,added,merges=original_sources()
 if len(merges)!=63683:
  raise ValueError("Original HF BPE merges count unexpectedly different")
 expected_merges=[]
 for merge in merges:
  if isinstance(merge,list):
   if len(merge)!=2:raise ValueError("HF merge malformed")
   expected_merges.append(merge[0]+" "+merge[1])
  elif isinstance(merge,str):
   expected_merges.append(merge)
  else:raise ValueError("Unexpected BPE merge type")
 total_tokens=total_merges=0
 mismatch=Counter()
 selected={}
 with MODEL.open("rb") as f:
  if rd(f,4)!=b"GGUF":raise ValueError("Not GGUF")
  version=u32(f)
  tensor_count=u64(f)
  meta_count=u64(f)
  if version!=3 or not 0<meta_count<10000:
   raise ValueError("Unqualified GGUF metadata form")
  for _ in range(meta_count):
   key=st(f)
   kind=u32(f)
   if key in ("tokenizer.ggml.tokens","tokenizer.ggml.merges"):
    if kind!=9 or u32(f)!=8:raise ValueError("Expected GGUF string-array")
    count=u64(f)
    if key=="tokenizer.ggml.tokens" and count!=65536:
     raise ValueError("Original GGUF output tokenizer width changed")
    if key=="tokenizer.ggml.merges" and count!=len(merges):
     raise ValueError("Original GGUF merge source width changed")
    for j in range(count):
     val=st(f)
     if key=="tokenizer.ggml.tokens":
      expected=tokens.get(j)
      if expected is not None and val!=expected:
       mismatch["special" if j in added else "ordinary"]+=1
      elif expected is not None:
       mismatch["equal_special" if j in added else "equal_ordinary"]+=1
      else:
       mismatch["unrepresented_output_id"]+=1
      total_tokens+=1
     else:
      if val!=expected_merges[j]:
       mismatch["merge_difference"]+=1
      total_merges+=1
   else:
    skip_value(f,kind)
  header_end=f.tell()
 if total_tokens!=65536 or total_merges!=63683:
  raise ValueError("Required source GGUF embedded byte/string sections absent")
 if mismatch["unrepresented_output_id"]!=1134:
  raise ValueError("Unknown native output classes changed")
 passed=bool(mismatch["merge_difference"]==0 and mismatch["special"]==0 and mismatch["ordinary"]==0)
 summary={
  "schema":"tensor64-older-lfm2-24b-official-HF-vs-GGUF-embedded-tokenizer-v1",
  "original_hf_tokenizer_sha256":SOURCE_SHA,
  "official_gguf_file_source_sha256":GGUF_SHA,
  "gguf_source_receipt_sha256":RECEIPT_SHA,
  "gguf_header_metadata_sha256":HEADER_SHA,
  "GGUF_version":version,
  "tensor_count_metadata_only":tensor_count,
  "embedded_source_output_tokens":total_tokens,
  "original_HF_defined_token_ids":len(tokens),
  "original_HF_added_token_ids":len(added),
  "embedded_merge_count":total_merges,
  "source_original_merged_count":len(expected_merges),
  "match_category_counts":dict(mismatch),
  "exact_public_BPE_and_special_glyph_parity":passed,
  "original_model_tensor_data_read":False,
  "native_tokenization_behavior_tested":False,
  "GPU_used":False,"model_inference_qualified":False,
  "read_to_header_byte_offset":header_end,
  "limitations":[
    "String/merge identity only; native runtime /tokenize still must pass on identical source text",
    "GGUF original padding/orphan output identities are not teacher-added vocabulary",
    "Original model weights not loaded; no inference, quality or teacher logits measured"
  ]
 }
 with OUT.open("x",encoding="utf8") as f:
  json.dump(summary,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(OUT.read_text(encoding="utf8"))!=summary:
  raise ValueError("Readback changed metadata report")
 print("GGUF_PUBLIC_TOKEN_PARITY_"+("PASS" if passed else "MISMATCH"),json.dumps({
  "report_sha256":sha(OUT),"passed":passed,
  "mismatches":dict(mismatch),"tensor_values_read":False},sort_keys=True))

if __name__=="__main__":main()
