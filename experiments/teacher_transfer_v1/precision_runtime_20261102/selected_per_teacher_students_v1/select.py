"""Select four distinct untrained teacher-specific student BPEs on DESIGN score.

Two previous versioned methods; no frozen Ultra-only answer, no model weights.
Selection across methods is exploratory because diagnostics were previously seen.
"""
import argparse,hashlib,json,os,shutil
from pathlib import Path

P=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
INPUTS={
 "merge_v1":(P/"model_specific_merge_optimization_v1_run01",
 "FOUR_MODEL_MERGE_OPTIMIZATION_RESEARCH_V1.json",
 "86e7d7dc2bc06514eaec3ec31ed0628ac5acaa69d3ccf9cc5f581eb42feb1a5c"),
 "piece_v2":(P/"model_specific_piece_bpe_v2_run01",
 "FOUR_ACTIVE_TEACHER_NATIVE_PIECE_BPE_EXPLORATORY_V2.json",
 "536ba2a8bf6b194d40e6f3aa8da1f2aa60056b560f1abc00d5d1e4945e7f6962")}
MODELS=("Nemotron35","Groot19","Qwen36","LingTiny")
CONTROL="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def model_info(method,root,doc,name):
 if method=="merge_v1":
  rec=doc["results"][name]
  profile=rec["chosen_profile_frozen_before_external_diagnostics"]
  score=rec["design_tune_profiles"][profile]["tune"]["predeclared_design_score"]
  path=root/(name+"_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json")
  return profile,score,rec["chosen_candidate_sha256"],path,rec["independent_diagnostics"]
 rec=doc["models"][name]
 profile=rec["chosen_variant_frozen_before_reused_diagnostics"]
 score=rec["two_design_tune_profiles"][profile]["predeclared_design_score"]
 path=root/(name+"_NATIVE_PIECE_ASCII16K_UNTRAINED.tokenizer.json")
 return profile,score,rec["new_student_tokenizer_sha256"],path,rec["REUSED_EXPLORATORY_diagnostics"]
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--out",required=True,type=Path)
 a=parser.parse_args()
 if a.out.exists():raise FileExistsError("Versioned private output must be create-only")
 receipts={}
 for method,(root,filename,digest) in INPUTS.items():
  f=root/filename
  if sha(f)!=digest:raise ValueError("Original method receipt hash drift")
  data=json.loads(f.read_text(encoding="utf8"))
  if data["GPU_used"] is not False:raise ValueError("Not tokenizer-only research")
  receipts[method]=(root,data)
 selected={}
 for model in MODELS:
  choices=[]
  for method,(root,report) in receipts.items():
   profile,score,pin,path,diagnostics=model_info(method,root,report,model)
   if sha(path)!=pin:raise ValueError("Original tokenizer bytes differ from source")
   choices.append({"method":method,"profile":profile,"score":float(score),
                   "sha256":pin,"path":str(path),"diagnostics":diagnostics})
  winner=max(choices,key=lambda x:(round(x["score"],8),x["method"]=="merge_v1"))
  selected[model]={
     "method":winner["method"],"profile":winner["profile"],
     "source_candidate_path":winner["path"],
     "source_candidate_sha256":winner["sha256"],
     "design_score":winner["score"],
     "other_method_design_scores":{c["method"]:c["score"] for c in choices},
     "exploratory_reused_diagnostics":winner["diagnostics"],
     "selected_on_design_only":True,
     "student_embedding_and_output_head_trained":False}
 if len({r["source_candidate_sha256"] for r in selected.values()})!=4 or CONTROL in (
        r["source_candidate_sha256"] for r in selected.values()):
  raise ValueError("Four new, unique students required; frozen control forbidden")
 oldmask=os.umask(0o077)
 try:a.out.mkdir(parents=True,mode=0o700)
 finally:os.umask(oldmask)
 for model,rec in selected.items():
  dest=a.out/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  with Path(rec["source_candidate_path"]).open("rb") as src,dest.open("xb") as output:
   shutil.copyfileobj(src,output)
  if sha(dest)!=rec["source_candidate_sha256"]:
   raise IOError("Original versioned optimized student changed")
  rec["private_selected_candidate_path"]=str(dest)
 report={
  "schema":"tensor64-selected-four-teacher-individual-ASCII16K-student-v1",
  "owner_policy":"FOUR_DISTINCT_NEW_STUDENT_TOKENIZERS_FROZEN_CONTROL_ONLY",
  "original_method_receipts":{key:v[2] for key,v in INPUTS.items()},
  "source_design_train_docs":20499,"design_source_group_tune_docs":2331,
  "selected":selected,
  "student_source_rights_authorized":False,
  "independent_diagnostic_lockbox":False,
  "posthoc_cross_method_selection_exploratory":True,
  "student_model_weights_trained":False,"GPU_used":False,
  "teacher_real_logits_scored":False,
  "retention_through":"2026-11-30"}
 private=a.out/"FOUR_SELECTED_STUDENTS_PRIVATE_V1.json"
 with private.open("x",encoding="utf8") as f:
  json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
 public=dict(report)
 public["selected"]={key:{k:v for k,v in rec.items() if k not in
       ("source_candidate_path","private_selected_candidate_path")}
       for key,rec in selected.items()}
 public["private_manifest_sha256"]=sha(private)
 aggregate=a.out/"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json"
 with aggregate.open("x",encoding="utf8") as f:
  json.dump(public,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
 if json.loads(aggregate.read_text(encoding="utf8"))!=public:
  raise IOError("Aggregate readback changed")
 print("FOUR_NEW_OPTIMIZED_STUDENTS_SELECTED",json.dumps({
   "aggregate_sha256":sha(aggregate),"private_sha256":sha(private),
   "models":{k:{"selected_method":v["method"],"sha256":v["source_candidate_sha256"],
                   "design_score":v["design_score"]} for k,v in selected.items()},
   "model_weights_untrained":True,"frozen_only_forbidden":True,
   "GPU_used":False},sort_keys=True))
if __name__=="__main__":
 main()
