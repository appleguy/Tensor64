"""Read GGUF v3 header metadata only, never model tensors or text samples.

Source weights hash already independently staged/verified. Header parser uses
Python stdlib, bounded metadata counts and never exposes tokenizer strings.
This cannot qualify an inference runtime or model correctness.
"""
from __future__ import annotations
import hashlib,json,struct
from pathlib import Path

ROOT=Path(r"F:\Tensor64-TeacherModels\LFM2-24B-A2B-OLD-OFFICIAL-Q4_K_M-6247d03b")
MODEL=ROOT/"LFM2-24B-A2B-Q4_K_M.gguf"
RECEIPT=ROOT/"VERIFIED_PUBLIC_SOURCE.json"
SIZE=14415473952
SHA="eb4d2d4d4e61b795726c2f526c4434ca6bc725ad7a783691b58681f025cf58f2"

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def rd(f,n):
 b=f.read(n)
 if len(b)!=n:raise EOFError("Truncated GGUF header")
 return b

def u32(f):
 return struct.unpack("<I",rd(f,4))[0]

def u64(f):
 return struct.unpack("<Q",rd(f,8))[0]

def st(f,limit=5000):
 n=u64(f)
 if n>limit:raise ValueError("Unbounded GGUF metadata string length")
 return rd(f,n).decode("utf8")

SCALARS={
 0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),
 5:("<i",4),6:("<f",4),7:("<B",1),10:("<Q",8),
 11:("<q",8),12:("<d",8),
}

def value(f,kind):
 if kind==8:return st(f,1<<20)
 if kind==9:
  base=u32(f)
  n=u64(f)
  if n>10_000_000:raise ValueError("Unreasonable GGUF array length")
  if base in SCALARS:
   _,length=SCALARS[base]
   f.seek(n*length,1)
  elif base==8:
   for _ in range(n):
    count=u64(f)
    if count>1<<20:raise ValueError("Token string exceeds 1MiB")
    f.seek(count,1)
  else:
   raise ValueError("Unsupported GGUF array primitive "+str(base))
  return {"array_type":base,"count":n}
 if kind in SCALARS:
  fmt,n=SCALARS[kind]
  return struct.unpack(fmt,rd(f,n))[0]
 raise ValueError("Unsupported GGUF metadata primitive "+str(kind))

def audit():
 if not RECEIPT.exists() or not MODEL.is_file():
  raise FileNotFoundError("Original public GGUF staging incomplete")
 meta=json.loads(RECEIPT.read_text(encoding="utf8"))
 if (meta["file_sha256"]!=SHA or meta["bytes"]!=SIZE or
     meta["model_inference_qualified"] is not False or
     meta["GPU_loaded"] is not False or MODEL.stat().st_size!=SIZE):
  raise ValueError("Source receipt disagrees with physical weights")
 wanted={
   "general.architecture","general.name","general.file_type",
   "tokenizer.ggml.model","tokenizer.ggml.eos_token_id",
   "tokenizer.ggml.bos_token_id","tokenizer.ggml.padding_token_id",
   "tokenizer.ggml.pad_token_id","tokenizer.ggml.unknown_token_id",
   "tokenizer.ggml.tokens","tokenizer.ggml.scores","tokenizer.ggml.token_type",
   "tokenizer.ggml.merges",
 }
 selected={}
 with MODEL.open("rb") as f:
  if rd(f,4)!=b"GGUF":raise ValueError("Not GGUF magic")
  version=u32(f)
  tensor_count=u64(f)
  count=u64(f)
  if version not in (2,3) or not (1<=count<=10000) or tensor_count<50:
   raise ValueError("Unsupported GGUF header")
  for i in range(count):
   key=st(f)
   kind=u32(f)
   parsed=value(f,kind)
   if key in wanted or key.endswith((".block_count",".embedding_length",".context_length")):
    selected[key]=parsed
  header_offset=f.tell()
 if not isinstance(selected.get("tokenizer.ggml.tokens"),dict):
  raise ValueError("No embedded source tokenizer metadata")
 if selected["tokenizer.ggml.tokens"]["count"] < 64400:
  raise ValueError("Published older tokenizer implausible")
 if selected.get("tokenizer.ggml.eos_token_id")!=7:
  raise ValueError("GGUF assistant EOS != official source 7")
 if selected.get("tokenizer.ggml.bos_token_id")!=1:
  raise ValueError("GGUF BOS != official source 1")
 # Some GGUF exporters may omit padding_token_id; if available it must
 # match source config id0. Never silently treat it as EOS.
 for name in ("tokenizer.ggml.padding_token_id","tokenizer.ggml.pad_token_id"):
  if name in selected and selected[name]!=0:
   raise ValueError("GGUF source PAD unexpectedly differs from source 0")
 out={
  "schema":"tensor64-original-lfm2-24b-q4km-header-identity-v1",
  "public_GGUF_full_source_SHA256":SHA,
  "staged_source_receipt_SHA256":sha(RECEIPT),
  "source_bytes":SIZE,"version":version,"tensor_count":tensor_count,
  "metadata_field_count":count,
  "metadata_end_offset":header_offset,
  "selected_metadata_no_token_strings":selected,
  "embedded_eos_matches_official_source":True,
  "embedded_bos_matches_official_source":True,
  "weights_or_tensor_values_read":False,
  "GPU_used":False,"inference_qualified":False,
  "does_not_validate_native_chat_template":True,
 }
 dest=ROOT/"GGUF_HEADER_METADATA_V1.json"
 with dest.open("x",encoding="utf8") as f:
  json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 if json.loads(dest.read_text(encoding="utf8"))!=out:
  raise ValueError("GGUF readback mismatch")
 print("GGUF_HEADER_IDENTITY_OK",json.dumps({
   "receipt_sha256":sha(dest),
   "metadata":selected,"tensor_count":tensor_count,
   "GGUF_version":version,
   "inference_qualified":False},sort_keys=True))
if __name__=="__main__":audit()
