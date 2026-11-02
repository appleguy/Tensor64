"""Source-bound, CPU-only 8K vs 16K student generation comparison.

Uses the *same* 20 public-safe prompts in greedy and temperature-0.7 modes,
with the existing SCO-339 repetition definition. Does not emit raw text or
make a model-training/tokenizer-causality or independent-review claim.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path

PROMPT_SHA="807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412"
EXPECTED={
 "CE":{"file_sha":"395b2b996340a3abc69a906c7cec76c6b9318d82aaf3def852bb7652b4b82733",
       "checkpoint_sha":"0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983",
       "tokenizer_sha":"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
       "vocab_size":16384},
 "KD":{"file_sha":"3acb46c82eb2c743dfd3f04a085c7b10982fc79055809b3d9607c8c86bcd12c6",
       "checkpoint_sha":"260add3a7c158812f3b749bf6402257c4f9f8946ed983a1738216169578c1e89",
       "tokenizer_sha":"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
       "vocab_size":16384},
 "BASE8K":{"checkpoint_sha":"5855afc10d727a616fadc18485b389666ac29bb51ff8e1eb8e622c4c587aff83",
       "tokenizer_sha":"1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66",
       "vocab_size":8192},
}
GPU2="GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
HOLDER="SCO-339-8K-TEXT-CONTROL-GPU2-20261102-V1-01"
CONDITIONS=("greedy","temperature_0.7")
def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
 return h.hexdigest()

def repetition_rate(ids:list[int],width:int=4)->float:
 if len(ids)<width:return 0.
 windows=[tuple(ids[i:i+width]) for i in range(len(ids)-width+1)]
 return 1.-len(set(windows))/len(windows)

def audit_model(name:str,data:dict,expected_prompt:dict[str,tuple[str,int]])->dict:
 pins=EXPECTED[name]
 if data.get("arm")!=name or data.get("label")!="UNCLEAN":raise ValueError("wrong arm/contamination label")
 if (data.get("prompt_rubric_sha256")!=PROMPT_SHA
     or data.get("checkpoint_sha256")!=pins["checkpoint_sha"]
     or data.get("tokenizer_sha256")!=pins["tokenizer_sha"]):
  raise ValueError("model/prompt/tokenizer provenance mismatch")
 if (data.get("max_new_tokens")!=128 or data.get("temperature")!=0.7 or
     data.get("top_k") is not None or data.get("top_p") is not None or
     data.get("prompt_format")!="raw prompt text; no chat template"):
  raise ValueError("generation settings mismatch")
 rows=data.get("results")
 if not isinstance(rows,list) or len(rows)!=40:raise ValueError("missing or extra generated samples")
 observed={}
 for row in rows:
  if not isinstance(row,dict):raise ValueError("row must be dict")
  pid,cond=row.get("prompt_id"),row.get("condition")
  if pid not in expected_prompt or cond not in CONDITIONS or (pid,cond) in observed:
   raise ValueError("unknown/duplicate prompt-condition")
  original,idx=expected_prompt[pid]
  if row.get("prompt")!=original or row.get("seed")!=339000+idx:
   raise ValueError("prompt text or seed identity mismatch")
  ids=row.get("token_ids")
  if not isinstance(ids,list) or not 1<=len(ids)<=128:
   raise ValueError("invalid generated token count")
  if any(type(x)!=int or x<0 or x>=pins["vocab_size"] for x in ids):
   raise ValueError("token outside original student vocabulary")
  if type(row.get("ended_eos"))!=bool or row["ended_eos"]!=(ids[-1]==0):
   raise ValueError("EOS metadata does not match original tokens")
  if not isinstance(row.get("text"),str):raise ValueError("UTF-8 decoded output missing")
  observed[(pid,cond)]={"rate":repetition_rate(ids),"severe":repetition_rate(ids)>=.5,
                        "eos":row["ended_eos"],"length":len(ids)}
 if len(observed)!=40 or any((pid,c) not in observed for pid in expected_prompt for c in CONDITIONS):
  raise ValueError("not identical full 20x2 panel")
 return observed

def summarize(rows:dict)->dict:
 r={}
 for cond in CONDITIONS:
  vals=[v for (pid,c),v in rows.items() if c==cond]
  if len(vals)!=20:raise ValueError("incomplete condition")
  r[cond]={"samples":20,
    "native_eos":sum(v["eos"] for v in vals),
    "severe_4gram_repetition":sum(v["severe"] for v in vals),
    "mean_4gram_repetition_fraction":statistics.mean(v["rate"] for v in vals),
    "median_4gram_repetition_fraction":statistics.median(v["rate"] for v in vals),
    "mean_output_tokens":statistics.mean(v["length"] for v in vals),
    "median_output_tokens":statistics.median(v["length"] for v in vals)}
 return r

def compare(panel:list[dict],ce:dict,kd:dict,base:dict,source_shas:dict,exit_record:dict)->dict:
 if not isinstance(panel,list) or len(panel)!=20:return_error()
 expected={}
 for i,p in enumerate(panel):
  if not isinstance(p,dict) or not isinstance(p.get("id"),str) or not isinstance(p.get("text"),str):
   raise ValueError("malformed prompt")
  if p["id"] in expected:raise ValueError("duplicate prompt ID")
  expected[p["id"]]=(p["text"],i)
 rows={"CE":audit_model("CE",ce,expected),"KD":audit_model("KD",kd,expected),
       "BASE8K":audit_model("BASE8K",base,expected)}
 # Result is authoritative only after the original native GPU2 supervisor
 # has written its exact EXIT/lease-release receipt.
 if (exit_record.get("holder")!=HOLDER or exit_record.get("gpu_uuid")!=GPU2
     or exit_record.get("exit_code")!=0 or exit_record.get("output_count")!=40
     or exit_record.get("output_sha256")!=source_shas["BASE8K"]
     or not exit_record.get("lease_release_sha256")
     or exit_record.get("error_type") or exit_record.get("lease_release_error_type")):
  raise ValueError("original 8K supervisor never established successful output and lease release")
 pairs={}
 for baseline in ("CE","KD"):
  by_condition={}
  for c in CONDITIONS:
   original=[rows[baseline][pid,c] for pid in expected]
   new=[rows["BASE8K"][pid,c] for pid in expected]
   by_condition[c]={
    "8K_nonsevere_where_16K_severe":sum(a["severe"] and not b["severe"] for a,b in zip(original,new)),
    "8K_severe_where_16K_nonsevere":sum(not a["severe"] and b["severe"] for a,b in zip(original,new)),
    "both_severely_repetitive":sum(a["severe"] and b["severe"] for a,b in zip(original,new)),
    "neither_severely_repetitive":sum(not a["severe"] and not b["severe"] for a,b in zip(original,new)),
    "8K_EOS_where_16K_no_EOS":sum(not a["eos"] and b["eos"] for a,b in zip(original,new)),
   }
  pairs["BASE8K_vs_"+baseline]=by_condition
 return {
   "schema":"tensor64-source-bound-8K-vs-16K-matched-20prompt-generation-v1",
   "status":"HOST / UNCLEAN; exploratory, no independent reviewer",
   "roles":["CE","KD","BASE8K"],
   "prompt_count":20,"conditions":list(CONDITIONS),
   "original_CE_KD_stage_a_training_positions_each":200015872,
   "original_BASE8K_training_positions":2999975936,
   "different_training_exposure_and_tokenizer_and_architecture":True,
   "neither_tokenizer_causal_nor_training_exposure_matched":True,
   "no_source_training_authorization":True,
   "no_model_loaded_by_aggregator":True,
   "no_raw_prompt_or_generated_text_emitted":True,
   "severe_repetition_definition":"1-distinct emitted four-token windows/all four-token windows >= 0.5",
   "source_sha256":source_shas,
   "summary":{k:summarize(v) for k,v in rows.items()},
   "paired_cases":pairs,
 }

def return_error():
 raise ValueError("expected 20 unique prompts")

def main():
 p=argparse.ArgumentParser()
 for k in ("ce","kd","base8k","exit","panel","output"):p.add_argument("--"+k,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError("never overwrite an analysis result")
 file_shas={"CE":sha(a.ce),"KD":sha(a.kd),"BASE8K":sha(a.base8k)}
 for key in ("CE","KD"):
  if file_shas[key]!=EXPECTED[key]["file_sha"]:raise ValueError(key+" immutable source hash drift")
 if sha(a.panel)!=PROMPT_SHA:raise ValueError("original 20 prompt source changed")
 ex=json.loads(a.exit.read_text(encoding="utf8"))
 report=compare(json.loads(a.panel.read_text(encoding="utf8"))["prompts"],
       json.loads(a.ce.read_text(encoding="utf8")),
       json.loads(a.kd.read_text(encoding="utf8")),
       json.loads(a.base8k.read_text(encoding="utf8")),file_shas,ex)
 report["exit_receipt_sha256"]=sha(a.exit)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
 if json.loads(a.output.read_text(encoding="utf8"))!=report:raise IOError("readback differs")
 print("SCO339_8K_VS_16K_AGGREGATE",json.dumps({
  "file_sha256":sha(a.output),"summary":report["summary"],
  "paired_greedy":{k:v["greedy"] for k,v in report["paired_cases"].items()},
  "source_is_unclean":True},sort_keys=True),flush=True)
if __name__=="__main__":main()
