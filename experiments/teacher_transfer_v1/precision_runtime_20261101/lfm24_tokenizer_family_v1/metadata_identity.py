"""Source-pinned original LFM24 tokenizer structural identity audit."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1")
LFM8=Path("/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/lfm-post/tokenizer.json")
ULTRA=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_20261030_v3/direct/tokenizer.json")
PINS={
 "LFM2.5_8B_POST":(LFM8,"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
 "LFM2.5_24B_POST":(ROOT/"LFM2.5_24B_POST.tokenizer.json","695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
 "LFM2.5_24B_BASE":(ROOT/"LFM2.5_24B_BASE.tokenizer.json","c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"),
 "LFM2_24B_OLDER":(ROOT/"LFM2_24B_OLDER.tokenizer.json","2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da"),
 "ULTRA":(ULTRA,"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
}

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def structure(doc):
 return {
 "model_type":doc["model"]["type"],
 "vocab_size":len(doc["model"]["vocab"]),
 "merges":len(doc["model"].get("merges",[])),
 "added_count":len(doc.get("added_tokens",[])),
 "pretokenizer_type":(doc.get("pre_tokenizer") or {}).get("type"),
 "decoder_type":(doc.get("decoder") or {}).get("type"),
 "normalizer_type":(doc.get("normalizer") or {}).get("type"),
 "post_processor_type":(doc.get("post_processor") or {}).get("type"),
 "ignore_merges":doc["model"].get("ignore_merges"),
 }

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--out",required=True,type=Path)
 a=p.parse_args()
 if a.out.exists():raise FileExistsError("create-only report")
 docs={}
 for name,(path,h) in PINS.items():
  if sha(path)!=h:raise RuntimeError("Source hash mismatch "+name)
  docs[name]=json.loads(path.read_text(encoding="utf8"))
 parts=("model","pre_tokenizer","decoder","normalizer","post_processor","added_tokens","truncation","padding")
 comparisons={}
 for other in ("LFM2.5_24B_POST","LFM2.5_24B_BASE","LFM2_24B_OLDER"):
  left=docs["LFM2.5_8B_POST"];right=docs[other]
  comparisons[other]={
    "same_components":{k:left.get(k)==right.get(k) for k in parts},
    "same_ordinary_vocab":left["model"]["vocab"]==right["model"]["vocab"],
    "ordinary_vocab_shared_byte_glyph_count":len(set(left["model"]["vocab"]) & set(right["model"]["vocab"])),
    "same_merge_sequence":left["model"].get("merges")==right["model"].get("merges"),
    "added_token_ids_shared":len({(x["content"],x["id"]) for x in left["added_tokens"]}&
                                 {(x["content"],x["id"]) for x in right["added_tokens"]}),
    "added_id_counts":(len(left["added_tokens"]),len(right["added_tokens"])),
    "diff_fields_at_top":sorted(k for k in set(left)|set(right) if left.get(k)!=right.get(k)),
    "diff_model_subkeys":sorted(k for k in set(left["model"])|set(right["model"]) if left["model"].get(k)!=right["model"].get(k)),
  }
  # For equal ordinary model, isolate any difference in source EOS behavior
  if left["model"]["vocab"]==right["model"]["vocab"] and left["model"].get("merges")==right["model"].get("merges"):
   comparisons[other]["ordinary_model_tokenizer_equivalent"]=True
  else:
   comparisons[other]["ordinary_model_tokenizer_equivalent"]=False
 result={"schema":"lfm24-original-tokenizer-structural-identity-v1",
         "sources":{k:{"sha256":PINS[k][1],**structure(v)} for k,v in docs.items()},
         "comparisons_to_lfm2_5_8b":comparisons,
         "GPU_used":False,"model_inference_used":False,
         "rights":"public tokenizer metadata; private corpus not opened"}
 with a.out.open("x",encoding="utf8") as f:
  json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
 print("LFM24_STRUCTURE_OK",json.dumps({"sha":sha(a.out),"comparisons":comparisons},sort_keys=True))
if __name__=="__main__":main()
