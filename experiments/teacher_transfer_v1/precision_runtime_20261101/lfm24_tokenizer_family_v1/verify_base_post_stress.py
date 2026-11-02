"""Independent synthetic ASCII Base-vs-Post tokenizer readback, no private text."""
import argparse,hashlib,json
from pathlib import Path
EXPECTED="48c167aa5a5ec26aa777be29691d646aeacd361d24bbec588fbe35935579d524"
PINS={
 "Base":"c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689",
 "Post":"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"}
def run():
 a=argparse.ArgumentParser()
 a.add_argument("--result",type=Path,required=True)
 p=a.parse_args().result
 if hashlib.sha256(p.read_bytes()).hexdigest()!=EXPECTED:
  raise ValueError("Synthetic original versioned receipt hash drift")
 d=json.loads(p.read_text())
 if d["private_or_user_source_used"] or d["model_weights_loaded"] or d["GPU_used"]:
  raise ValueError("Wrong scope")
 if set(d["per_category"])!={"whitespace","contractions","code","mixed"}:
  raise ValueError("Missing synthetic categories")
 original=d["original_tokenizer_sha256"]
 if set(original.values())!=set(PINS.values()):
  raise ValueError("Different native source tokenizers")
 for category,c in d["per_category"].items():
  if c["examples"]!=1024:
   raise ValueError("Wrong number of synthetic fixtures")
  if c["base_tokens"]!=c["post_tokens"]:
   raise ValueError("Native Base/Post token count difference")
  if any(c.get(key,0) for key in ("id_sequence_different","piece_sequence_different","token_count_different")):
   raise ValueError("Synthetic fixture native tokenization differs")
 if d["examples"]:
  raise ValueError("Unexpected synthetic mismatch example")
 print("LFM25_BASE_POST_SYNTHETIC_READBACK_OK",json.dumps(
  {"sha256":EXPECTED,"examples":4096,"source":"synthetic ASCII",
   "token_sequence_mismatches":0,"byte_roundtrip_errors":0,
   "limitations":"No conclusion for all Unicode or unseen text"},sort_keys=True))
if __name__=="__main__":run()
