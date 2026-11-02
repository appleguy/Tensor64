"""Teacher-specific 16K BPE overlap prototypes, strictly CPU-only.

Maintain source pre-tokenizer and byte alphabet, choose merge-rank ordered
reachable vocabulary; reassign native student EOS0/PAD1. This DOES NOT
create a trained student or a losslessly equivalent teacher tokenizer.
"""
import json,hashlib,copy,unicodedata
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel
ROOT=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101")
OUT=ROOT/"CUSTOM_16K_TOKENIZERS_V1"
PINS=json.loads((ROOT/"TOKENIZERS_AND_TEMPLATES_V1"/"OFFICIAL_TOKENIZER_SOURCES_V1.json").read_text())
U=Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")
U_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
EOS="<|endoftext|>";PAD="<|pad|>"
PUBLIC=[
 "Explain why the Moon has phases in one sentence.",
 "What is two plus three?",
 "Write a brief greeting to a visitor.",
 "Describe the water cycle for a child.",
 "What is an integer?",
 "Summarize how a bicycle works.",
 "Give one example of a fair decision.",
 "What is the capital of Japan?",
 "Provide two short safety tips for a soldering iron.",
 "In Python, write a function that doubles an integer.",
 "Explain the difference between a byte and a bit.",
 "Make a friendly, concise answer to the phrase: Hello!",
 "def mix(a, b):\n    return (a + b) // 2",
 "JSON example: {\"name\": \"Ada\", \"active\": true, \"count\": 42}",
 "URL: https://example.org/docs?q=a%2Fb&src=ml",
 "French: Bonjour, comment ça va ?",
 "German: Schöne Grüße und gute Nacht!",
 "Japanese: こんにちは、世界。",
 "Spanish: ¡Buenos días! ¿Cómo estás?",
 "Math: ∀x∈ℕ, x²≥0; π≈3.14159.",
 "Short answer: Yes.",
 "We should stop here. Thank you.",
 "A 4090 is a GPU; a CPU is different.",
 "Once upon a time a tiny computer learned to talk.",
]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def unpack_pair(row):
 if isinstance(row,str):
  parts=row.split(" ",1)
  if len(parts)!=2:raise ValueError("unexpected BPE merge row")
  return tuple(parts)
 if isinstance(row,list) and len(row)==2:
  return tuple(row)
 raise ValueError("unknown BPE merge representation")
def make_candidate(parent_doc,name):
 parent_vocab=parent_doc["model"]["vocab"]
 all_added={t["content"] for t in parent_doc.get("added_tokens",[])}
 base=sorted(ByteLevel.alphabet(),key=lambda x:parent_vocab.get(x,10**9))
 if len(base)!=256 or len(set(base))!=256 or any(x not in parent_vocab for x in base):
  raise ValueError("teacher base byte alphabet not intact")
 selected=set(base)
 retained=[]
 inspected=0
 missing_parent=0
 unreached=0
 for item in parent_doc["model"]["merges"]:
  a,b=unpack_pair(item);out=a+b
  inspected+=1
  if out not in parent_vocab:
   missing_parent+=1
   continue
  if a not in selected or b not in selected:
   unreached+=1
   continue
  if out in selected:
   continue
  if out in all_added or out in (EOS,PAD):
   raise ValueError("special token accidentally merged")
  retained.append(item)
  selected.add(out)
  if len(selected)==16382:break
 if len(selected)!=16382:
  raise ValueError(f"only {len(selected)} reachable teacher byte pieces under 16K budget")
 # The candidate has exactly two *new* native student specials. Original
 # teacher special IDs are not used for outputs, even where spelling overlaps.
 ordered=sorted(selected,key=lambda x:parent_vocab[x])
 mapped={EOS:0,PAD:1}
 mapped.update({x:i+2 for i,x in enumerate(ordered)})
 if len(mapped)!=16384 or len(set(mapped.values()))!=16384:raise ValueError("native 16K index collision")
 child=copy.deepcopy(parent_doc)
 child["model"]["vocab"]=mapped
 child["model"]["merges"]=retained
 child["model"]["unk_token"]=None
 child["added_tokens"]=[
  {"id":i,"content":s,"single_word":False,"lstrip":False,
    "rstrip":False,"normalized":False,"special":True}
  for i,s in enumerate((EOS,PAD))]
 child["padding"]=None
 child["truncation"]=None
 child["post_processor"]=None
 parsed=Tokenizer.from_str(json.dumps(child,ensure_ascii=False))
 if parsed.get_vocab_size(with_added_tokens=True)!=16384:
  raise ValueError("candidate runtime vocabulary differs from 16K")
 if parsed.token_to_id(EOS)!=0 or parsed.token_to_id(PAD)!=1:
  raise ValueError("candidate EOS/PAD incorrect")
 stats={"parent_vocab_size":len(parent_vocab),
        "source_merges_total":len(parent_doc["model"]["merges"]),
        "candidate_merges":len(retained),
        "original_merges_scanned":inspected,
        "source_merges_with_no_model_vocab_output_before_cutoff":missing_parent,
        "source_merges_not_reachable_before_cutoff":unreached,
        "byte_base_glyphs_kept":len(base),
        "native_student_vocab":len(mapped),
        "source_merge_order_preserved":True,
        "strict_teacher_merge_list_prefix":inspected==len(retained),
        "prefix_subset_algorithm_guaranteed_exact":False,
        "parent_special_IDs_retained":False,
        "student_EOS_ID":0,"student_PAD_ID":1,
        "candidate_is_untrained":True}
 return child,parsed,stats
def measures(t,ref,src,tag):
 ends_t=[];ends_s=[];tks=[];other=[];roundtrips=[]
 for s in PUBLIC:
  n=t.encode(s,add_special_tokens=False)
  m=ref.encode(s,add_special_tokens=False)
  sp=src.encode(s,add_special_tokens=False)
  endt={b for a,b in n.offsets if b>a and b<=len(s)}
  ends={b for a,b in m.offsets if b>a and b<=len(s)}
  end_teacher={b for a,b in sp.offsets if b>a and b<=len(s)}
  if not end_teacher:raise ValueError("empty source tokenizer")
  ends_t.append(len(endt & end_teacher))
  ends_s.append(len(endt))
  tks.append(len(n.ids))
  other.append(len(m.ids))
  roundtrips.append(n.tokenizer if False else t.decode(n.ids,skip_special_tokens=False))
 # In Unicode-heavy examples the normalization/pretokenizer can change decoded
 # text; record this explicitly rather than falsifying byte-identical behavior.
 identical=sum(x==s for x,s in zip(roundtrips,PUBLIC))
 nfc_equal=sum(x==unicodedata.normalize("NFC",s) for x,s in zip(roundtrips,PUBLIC))
 return {"tag":tag,"texts":len(PUBLIC),
   "native_student_tokens":sum(tks),
   "existing_Ultra_tokens":sum(other),
   "token_count_vs_Ultra":sum(tks)/sum(other),
   "native_student_endpoints_at_teacher_boundaries":sum(ends_t),
   "native_student_endpoints_total":sum(ends_s),
   "share_student_endpoints_at_teacher_boundaries":sum(ends_t)/sum(ends_s),
   "decoded_exact_input_count":identical,
   "decoded_NFC_input_count":nfc_equal}
def main():
 result_path=OUT/"OVERLAP_COMPARISON_V1.json"
 if result_path.exists():raise FileExistsError("immutable overlap experiment")
 if sha(U)!=U_SHA:raise ValueError("original 16K Ultra tokenizer changed")
 ultr=Tokenizer.from_file(str(U))
 allres={}
 for label,key in (("Groot","Groot_BF16"),("Nemotron","Nemotron_3_5_BF16")):
  info=PINS["roots"][key]
  p=Path(info["dir"])/"tokenizer.json"
  if sha(p)!=next(x["sha256"] for x in info["files"] if x["name"]=="tokenizer.json"):
   raise ValueError("official teacher tokenizer SHA changed")
  parent_doc=json.loads(p.read_text(encoding="utf8"))
  child,parsed,stats=make_candidate(parent_doc,label)
  if any(parsed.token_to_id(s) not in (0,1) for s in (EOS,PAD)):
   raise ValueError("native student special IDs drift")
  file=OUT/(label.upper()+"_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json")
  if file.exists():raise FileExistsError("candidate tokenizer already present")
  file.write_text(json.dumps(child,sort_keys=True,ensure_ascii=False)+"\n",encoding="utf8")
  # Reader-from-file parity is part of the artifact contract.
  from_disk=Tokenizer.from_file(str(file))
  if from_disk.get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("tokenizer serialized runtime readback failed")
  orig=Tokenizer.from_file(str(p))
  mm=measures(from_disk,ultr,orig,label)
  uu=measures(ultr,ultr,orig,label+"_Ultra_baseline")
  allres[label]={"original_teacher_sha256":sha(p),"candidate_sha256":sha(file),
    "candidate_filename":file.name,
    "model_topology":stats,"synthetic_panel":mm,"Ultra_comparison":uu,
    "checkpoint_head_transplant_performed":False,"student_training_done":False}
  print("16K_TEACHER_OVERLAP_CANDIDATE",json.dumps({
    "teacher":label,"vocab":16384,"stats":stats,
    "custom_tokens":mm["native_student_tokens"],
    "Ultra_tokens":uu["native_student_tokens"],
    "custom_shared_pct":round(mm["share_student_endpoints_at_teacher_boundaries"]*100,3),
    "Ultra_shared_pct":round(uu["share_student_endpoints_at_teacher_boundaries"]*100,3),
    "custom_exact_decoded":mm["decoded_exact_input_count"],
    "custom_nfc_decoded":mm["decoded_NFC_input_count"],
    "tokenizer_sha":sha(file)},sort_keys=True),flush=True)
 result={"schema":"t64-two-teacher-specific-16k-untrained-tokenizer-overlap-v1",
  "models":allres,"student_architecture":"Ultra16k unchanged, candidate vocab only",
  "memory_GiB_added_for_deployed_student":0,
  "vocab_size":16384,"source":"new public synthetic 24-string corpus",
  "GPU_used":False,"no_model_weights_or_training_accessed":True,
  "no_source_or_evaluation_data":True,"no_teacher_output_distribution_measured":True,
  "metric_limits":"Synthetic examples only; common character offsets are not full cross-token likelihoods or real training entropy."}
 result_path.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf8")
 print("16K_TEACHER_OVERLAP_RESULT_SHA",sha(result_path),flush=True)
if __name__=="__main__":main()
