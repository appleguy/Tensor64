"""CPU-only official Groot/Nemotron tokenizer and reasoning-mode semantic audit.

No source evaluation data, GPU calls or model weights. Uses exactly the
publisher model config/chat template pinned in OFFICIAL_TOKENIZER_SOURCES_V1.
"""
from pathlib import Path
import json,hashlib,statistics
from transformers import AutoTokenizer,PreTrainedTokenizerFast
ROOT=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101")
SRC=ROOT/"TOKENIZERS_AND_TEMPLATES_V1"
OUT=ROOT/"PINNED_NO_THINK_TOKENIZER_AUDIT_V1.json"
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
]
STU=Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")
STU_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def boundaries(tokenizer,s):
 encoded=tokenizer(s,add_special_tokens=False,return_offsets_mapping=True)
 ids=encoded["input_ids"]
 if len(ids)!=len(encoded["offset_mapping"]):raise ValueError("token offsets invalid")
 offsets=encoded["offset_mapping"]
 ends={int(end) for start,end in offsets if end>start and end<=len(s)}
 return ids,ends
def main():
 if OUT.exists():raise FileExistsError("output immutable")
 pins=json.loads((SRC/"OFFICIAL_TOKENIZER_SOURCES_V1.json").read_text())
 if sha(STU)!=STU_SHA:raise ValueError("Ultra source tokenizer changed")
 student=PreTrainedTokenizerFast(tokenizer_file=str(STU),eos_token='<|endoftext|>',pad_token='<|pad|>')
 # AutoTokenizer loading from parent may choose a different config. Strictly check native EOS.
 if student.eos_token_id!=0:raise ValueError("Ultra student EOS not zero")
 out={}
 for label in ("Groot_BF16","Nemotron_3_5_BF16"):
  source=pins["roots"][label]
  p=Path(source["dir"])
  for f in source["files"]:
   if sha(p/f["name"])!=f["sha256"]:raise ValueError("pinned source mismatch "+label)
  tok=AutoTokenizer.from_pretrained(str(p),local_files_only=True,trust_remote_code=False,use_fast=True)
  if label=='Nemotron_3_5_BF16' and not tok.chat_template:
   jinja=p/'chat_template.jinja'
   if sha(jinja)!='58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9':
    raise ValueError('official Nemotron chat Jinja SHA drift')
   tok.chat_template=jinja.read_text(encoding='utf8')
  messages=[{"role":"system","content":"Answer briefly and accurately. Do not include hidden reasoning."},
            {"role":"user","content":PUBLIC[0]}]
  generated={}
  for enabled in (False,True):
   rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=enabled)
   native=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=enabled)
   tids=native.input_ids if hasattr(native,'input_ids') else native
   if isinstance(tids,list) and tids and isinstance(tids[0],list):tids=tids[0]
   if not isinstance(tids,list):raise ValueError("unexpected official chat-template tokenization return shape: "+type(tids).__name__)
   if tids!=tok(rendered,add_special_tokens=False)["input_ids"]:raise ValueError("chat template tokenization not roundtrippable")
   generated["no_thinking" if not enabled else "thinking"]={
    "formatted_chars":len(rendered),"token_count":len(tids),
    "formatted_sha256":hashlib.sha256(rendered.encode("utf8")).hexdigest(),
    "last_140_visible":rendered[-140:],
    "has_think_open":"<think>" in rendered,"has_think_close":"</think>" in rendered,
    "has_im_end":"<|im_end|>" in rendered,
    "has_assistant_header":"assistant" in rendered[-220:],
   }
  metrics=[]
  for q in PUBLIC:
   t,ts=boundaries(tok,q);s,ss=boundaries(student,q)
   metrics.append({"student_count":len(s),"teacher_count":len(t),
     "student_boundaries":len(ss),"shared_boundaries":len(ss & ts),
     "student_endpoints":len(ss),"total_visible_chars":len(q)})
  out[label]={
   "checkpoint_repo":source["repo"],"revision":source["revision"],
   "tokenizer_sha256":sha(p/"tokenizer.json"),
   "tokenizer_file_bytes":(p/"tokenizer.json").stat().st_size,
   "vocab_size":tok.vocab_size,"eos_id":tok.eos_token_id,
   "pad_id":tok.pad_token_id,
   "eos_token":tok.eos_token,"pad_token":tok.pad_token,
   "mode_templates":generated,
   "modes_template_differ":generated["no_thinking"]["formatted_sha256"]!=generated["thinking"]["formatted_sha256"],
   "public_12_texts":{"teacher_tokens":sum(m["teacher_count"] for m in metrics),
    "student_tokens":sum(m["student_count"] for m in metrics),
    "student_endpoint_share_at_teacher_boundary":sum(m["shared_boundaries"] for m in metrics)/sum(m["student_boundaries"] for m in metrics),
    "samples":len(metrics),
    "fully_counted_char_offsets":True},
   "no_actual_model_logits":True,"no_sample_outputs_generated":True
  }
  print("NO_THINK_TEMPLATE_CPU",json.dumps({
    "model":label,"vocab":tok.vocab_size,"eos":tok.eos_token_id,"pad":tok.pad_token_id,
    "different_modes":out[label]["modes_template_differ"],
    "nonthink_tail":generated["no_thinking"]["last_140_visible"],
    "think_tail":generated["thinking"]["last_140_visible"],
    "endpoint_share":out[label]["public_12_texts"]["student_endpoint_share_at_teacher_boundary"]},ensure_ascii=False),flush=True)
 result={"schema":"t64-GrootNemotron-two-tokenizers-chat-switch-v1","candidate_experiments":out,
   "Ultra_student_tokenizer_sha256":STU_SHA,
   "source_class":"new 12 synthetic public prompts, no C1/selection/lockbox",
   "GPU_inference":False,"no_private_data_emitted":True,"teacher_soft_targets_generated":False}
 OUT.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf8")
 print("NO_THINK_CPU_RECEIPT",sha(OUT),flush=True)
if __name__=="__main__":main()
