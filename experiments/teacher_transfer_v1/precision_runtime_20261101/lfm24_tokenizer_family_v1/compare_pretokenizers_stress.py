"""Deterministic 4096 ASCII string stress test of official LFM2.5 Base vs Post.

Synthetic only, no user/private text, no inference, no CUDA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import itertools
import random
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1")
BASE=ROOT/"LFM2.5_24B_BASE.tokenizer.json"
POST=ROOT/"LFM2.5_24B_POST.tokenizer.json"
PINS={BASE:"c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689",
      POST:"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"}
LEFT=("A","foo","x1","hello","3","http://","&","(a)","a_b","comma,","path/","()","---","0xFF", "name=bar","quote'")
RIGHT=("b","bar","<3","world","42","//","?q=x","(z)","c_d","semicolon;","page","{}","--","0x01","name=baz","'quote")
SEPS=(" ","  ","\t","\n","\r","\r\n"," \n","\n "," \r\n ","\n\n"," \t ", " \n\n"," \r", "\r ", "\t\n", "\n\t")
SUFFIX=("'s","'t","'re","'ve","'m","'ll","'d","'S","'T","'RE","'VE","'M","'LL","'D","'Sh","'tide")
SUBJECTS=("I","you","he","she","it","we","they","nothing","somebody","nobody","who",
          "what","there","here","this","that","MyName","abc","TEST","US","AI","CPU","GPU",
          "1","2","42","word","code","foo","bar","pre","post")
CODE=(
 "def f(x):","return 1","foo_bar = 17","snake_case","HTTP/2","GET /v1",
 "https://x.y","path/to/file","JSON:{}",'{"k":"v"}',"a&b?c=d",
 "0xABCDEF","4.5e-12","== != <= >=","--param=a","x++;","{x:42}",
 "[](){}","\\n\\r","if(a){b();}","bytes([255])","f\"{x}\"",
 "// comment","a.b.c","Error:42","42ms","01:02:03","[DEBUG]",
 "Hello, world!","VALUE: $5.00","--flag","a\n  b"
)
TAIL=(" x"," y","\n"," \n"," a=","_b","; ","++","-t","42","/n","\\t",
      "\"quoted\"","(value)","()","\r\n")
assert len(LEFT)==len(RIGHT)==len(SEPS)==len(TAIL)==16
assert len(SUBJECTS)==len(CODE)==32

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()

def texts():
 for i in range(1024):
  l,r,s=LEFT[(i//64)%16],RIGHT[(i//4)%16],SEPS[i%16]
  yield "whitespace",l+s+r
 for i in range(1024):
  left=SUBJECTS[i//32]
  suf=SUFFIX[(i//2)%16]
  punct=("",".")[i%2]
  yield "contractions",left+suf+punct
 for i in range(1024):
  piece=CODE[i//32]
  tail=TAIL[(i//2)%16]
  punct=(""," //")[i%2]
  yield "code",piece+tail+punct
 rng=random.Random(20261102)
 chunks=list(CODE)+list(LEFT)+list(RIGHT)+list(SUBJECTS)
 for i in range(1024):
  n=rng.randrange(2,6)
  parts=[chunks[rng.randrange(len(chunks))] for _ in range(n)]
  separators=[SEPS[rng.randrange(len(SEPS))] for _ in range(n-1)]
  out=parts[0]
  for s,v in zip(separators,parts[1:]):
   out+=s+v
  yield "mixed",out

def ends(x):
 return list(itertools.accumulate(len(s.encode("utf8")) for s in x))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists():
  raise FileExistsError("Create-only synthetic result expected")
 for p,want in PINS.items():
  if sha(p)!=want:raise ValueError("Public original tokenizer SHA mismatch")
 b=Tokenizer.from_file(str(BASE))
 t=Tokenizer.from_file(str(POST))
 stats=defaultdict(Counter)
 samples=defaultdict(list)
 aggregate_text_hasher=hashlib.sha256()
 for idx,(category,text) in enumerate(texts()):
  if not text.isascii():
   raise ValueError("Generator emitted nonASCII text")
  aggregate_text_hasher.update(category.encode()+b"\x00"+text.encode()+b"\n")
  x=b.encode(text,add_special_tokens=False)
  y=t.encode(text,add_special_tokens=False)
  if b.decode(x.ids,skip_special_tokens=False)!=text:
   raise ValueError("Base source original round-trip failed")
  if t.decode(y.ids,skip_special_tokens=False)!=text:
   raise ValueError("Post source original round-trip failed")
  counts=stats[category]
  counts["examples"]+=1
  counts["bytes"]+=len(text)
  counts["base_tokens"]+=len(x.ids)
  counts["post_tokens"]+=len(y.ids)
  if x.ids!=y.ids:
   counts["id_sequence_different"]+=1
   if len(samples[category])<5:
    samples[category].append({"synthetic_example":text,"base_tokens":len(x.ids),"post_tokens":len(y.ids)})
  if x.tokens!=y.tokens:
   counts["piece_sequence_different"]+=1
  if len(x.ids)!=len(y.ids):
   counts["token_count_different"]+=1
  if len(x.ids)>counts["max_tokens_one_example"]:counts["max_tokens_one_example"]=len(x.ids)
  if len(y.ids)>counts["max_tokens_one_example"]:counts["max_tokens_one_example"]=len(y.ids)
  # No need to claim every exact byte endpoint for differing original token
  # IDs: both original source tokenizers have same ByteLevel model+decoder.
  if len(x.ids)!=len(y.ids):
   counts["count_difference_sum"]+=len(x.ids)-len(y.ids)
  counts["unique_length_"+str(min(len(text)//16,16))]+=1
 if set(stats)!={"whitespace","contractions","code","mixed"} or any(c["examples"]!=1024 for c in stats.values()):
  raise ValueError("Synthetic panel enumeration count drift")
 out={
    "schema":"tensor64-lfm25-base-post-tokenizer-synthetic-stress-v1",
    "original_tokenizer_sha256":{str(k):v for k,v in PINS.items()},
    "private_or_user_source_used":False,
    "synthetic_generator_sha256":aggregate_text_hasher.hexdigest(),
    "model_weights_loaded":False,
    "GPU_used":False,
    "per_category":{k:dict(v) for k,v in stats.items()},
    "examples":[*samples["whitespace"],*samples["contractions"],*samples["code"],*samples["mixed"]],
    "note":"Synthetic exact original tokenizer IDs; no teacher probability, KD quality, or general corpus claim."
 }
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open("x",encoding="utf8") as f:
  json.dump(out,f,sort_keys=True,indent=2,ensure_ascii=True);f.write("\n")
 if json.loads(a.out.read_text(encoding="utf8"))!=out:raise IOError("Result file changed on readback")
 print("LFM25_PRETOKENIZER_STRESS_DONE",json.dumps({
  "sha256":sha(a.out),
  "original_text_sha256":aggregate_text_hasher.hexdigest(),
  "per_category":{k:{m:v for m,v in c.items() if m in (
    "examples","id_sequence_different","piece_sequence_different","token_count_different","base_tokens","post_tokens"
  )} for k,c in stats.items()}
 },sort_keys=True))

if __name__=="__main__":main()
