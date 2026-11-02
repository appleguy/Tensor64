"""Teacher-native emitted PIECES -> newly trained separate ASCII16K BPE students.

CPU-only scientific research. Training iterator sees only native ordinary ASCII
teacher pieces from original DESIGN TRAIN. This is NOT model training or exact
teacher BPE prefix. Web/Wiki reused diagnostics are exploratory.
"""
from __future__ import annotations
import argparse,hashlib,json,os,random,sys,time
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model_specific_merge_optimization_v1"))
import execute as previous
native=previous.native

PROFILES={"bytelevel_no_regex":False,"bytelevel_regex":True}
STUDENTS=previous.NATIVE
BASE=previous.D
ROOT=BASE/"model_specific_piece_bpe_v2_run01"
PIECES_CAP=96
SELECT_DENOMINATOR=3
SOURCE_SPEC_OLD=previous.PANEL_PIN

def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):h.update(block)
 return h.hexdigest()

def native_pieces(original_tok,original_doc,rows,model):
 specials={int(x["id"]) for x in original_doc["added_tokens"]}
 selected=[]
 count=Counter()
 for row in rows:
  h=row["source_doc_hash"]
  if int(hashlib.sha256(h.encode("utf8")).hexdigest()[:16],16)%SELECT_DENOMINATOR!=0:
   continue
  count["selected_training_source_docs"]+=1
  enc=original_tok.encode(row["text"],add_special_tokens=False)
  if specials&set(enc.ids):
   count["source_control_doc_excluded"]+=1
   continue
  pieces=[native.piece_bytes(t) for t in enc.tokens]
  if any(b is None or not b or not b.isascii() for b in pieces):
   count["source_nonascii_or_hole_doc_excluded"]+=1
   continue
  if b"".join(pieces)!=row["text"].encode("ascii"):
   count["source_nonnative_byte_decode_excluded"]+=1
   continue
  if len(pieces)>PIECES_CAP:
   indices=sorted(random.Random(int(h[:16],16)).sample(range(len(pieces)),PIECES_CAP))
   pieces=[pieces[j] for j in indices]
  repetitions=max(1,round(2*previous.DOMAIN_WEIGHTS[model][row["source_dataset"]]))
  segments=[p.decode("ascii") for p in pieces]
  selected.append((segments,repetitions))
  count["sampled_native_piece_types_total"]+=len(pieces)
  count["replicated_piece_training_examples"]+=len(pieces)*repetitions
 if count["selected_training_source_docs"]<3000 or count["replicated_piece_training_examples"]<300000:
  raise ValueError("Source model conditional piece corpus underpopulated")
 if sum(count[k] for k in ("source_control_doc_excluded",
       "source_nonascii_or_hole_doc_excluded","source_nonnative_byte_decode_excluded"))>count["selected_training_source_docs"]*.01:
  raise ValueError("Too many source teacher tokenization exclusions")
 return selected,dict(count)


def new_student(piece_data,use_regex,model):
 student=Tokenizer(models.BPE(unk_token=None))
 student.pre_tokenizer=pre_tokenizers.ByteLevel(
  add_prefix_space=False,use_regex=use_regex)
 student.decoder=decoders.ByteLevel()
 trainer=trainers.BpeTrainer(vocab_size=16384,min_frequency=2,
       initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
       special_tokens=[native.EOS,native.PAD],show_progress=False)
 def segments():
  for pieces,repetitions in piece_data:
   for item in pieces:
    for _ in range(repetitions):
     yield item
 student.train_from_iterator(segments(),trainer=trainer)
 doc=json.loads(student.to_str())
 selected=set(doc["model"]["vocab"])-{native.EOS,native.PAD}
 native.validate_child(doc,doc["model"]["merges"],selected)
 if doc.get("normalizer") is not None:
  raise ValueError("Student inherits lossy normalization")
 for x in ("a,b:c", " \r\n\t\n", "e\u0301", "é", "東京", "🚀", "A\x00B",
           "def f(x):\n  return 3"):
  native.encode_exact(student,doc,x)
 # Negative-test source no high-byte learned merge; actual validation above
 # already enforces it by inverse raw ByteLevel bytes.
 if student.get_vocab_size(with_added_tokens=True)!=16384:
  raise ValueError("Native source BPE trainer did not reach full ASCII16K")
 return student,doc


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",required=True,type=Path)
 args=ap.parse_args()
 if args.out.exists():
  raise FileExistsError("Never overwrite prior teacher-piece experiment")
 start=time.monotonic()
 all_design=previous.rows(previous.PANEL/"design.jsonl",
       previous.SOURCE_PIN["design"],"design")
 if len(all_design)!=22830:raise ValueError("Design source changed")
 if sha(previous.PANEL/"PANEL_MANIFEST_V2.json")!=SOURCE_SPEC_OLD:
  raise ValueError("Panel source SHA changed")
 train,tune=previous.split_design(all_design)
 originals={}
 for model,(path,sha_pin) in STUDENTS.items():
  if sha(path)!=sha_pin:
   raise ValueError("Native source tokenizer drift")
  originals[model]=(Tokenizer.from_file(str(path)),json.loads(path.read_text(encoding="utf8")))
 if sha(previous.ULTRA[0])!=previous.ULTRA[1]:
  raise ValueError("Historical benchmark source drift")
 control=(Tokenizer.from_file(str(previous.ULTRA[0])),
          json.loads(previous.ULTRA[0].read_text(encoding="utf8")))
 print("PIECE_CORPUS_DESIGN_LOCKED",json.dumps(
  {"source_training":len(train),"source_tuning":len(tune),
   "diagnostics_previously_viewed":True,"models":list(STUDENTS)},sort_keys=True),flush=True)
 models_out={}
 selected={}
 for model in STUDENTS:
  orig_tok,orig_doc=originals[model]
  pieces,counts=native_pieces(orig_tok,orig_doc,train,model)
  measurements={}
  best=None
  for profile,use_regex in PROFILES.items():
   student,doc=new_student(pieces,use_regex,model)
   tuning=previous.measures(student,doc,orig_tok,orig_doc,
       [row["text"] for row in tune],*control,bootstrap=False)
   tuning["predeclared_design_score"]=tuning["C_s"]+0.25*(tuning["compression_ratio_vs_historical"]-1)
   measurements[profile]=tuning
   key=(tuning["predeclared_design_score"],tuning["C_s"],
        tuning["student_bytes_per_token"],-list(PROFILES).index(profile))
   if best is None or key>best[0]:
    best=(key,profile,student,doc)
  if best is None:raise ValueError("No valid teacher-native-piece BPE candidate")
  _,choice,tokenizer,doc=best
  selected[model]=(choice,tokenizer,doc)
  models_out[model]={
   "predeclared_source_prior":previous.DOMAIN_WEIGHTS[model],
   "training_teacher_native_piece_samples":counts,
   "two_design_tune_profiles":measurements,
   "chosen_variant_frozen_before_reused_diagnostics":choice,
   "teacher_native_tokenizer_sha256":STUDENTS[model][1],
   "student_trained_weights_or_head":False}
  print("PIECE_STUDENT_FROZEN",json.dumps({
   "model":model,"selected":choice,
   "tune_Cs":round(measurements[choice]["C_s"],6),
   "tune_compression_ratio":round(measurements[choice]["compression_ratio_vs_historical"],6),
   "teacher_native_piece_samples":counts["replicated_piece_training_examples"],
   "elapsed_seconds":round(time.monotonic()-start,1)},sort_keys=True),flush=True)
  del pieces
 if selected["Qwen36"][2]["model"]["vocab"]==selected["Groot19"][2]["model"]["vocab"]:
  raise ValueError("Different Qwen/Groot source task priors resulted in identical student BPE vocabularies")
 # All selection decisions above are frozen before reading known-reused
 # diagnostics. These data are NOT a new independent holdout.
 panels={
   "webdomain_diagnostic":previous.rows(previous.PANEL/"webdomain_diagnostic.jsonl",
            previous.SOURCE_PIN["webdomain_diagnostic"],"webdomain_diagnostic"),
   "wikipedia_diagnostic":previous.rows(previous.PANEL/"wikipedia_diagnostic.jsonl",
            previous.SOURCE_PIN["wikipedia_diagnostic"],"wikipedia_diagnostic"),
   "legacy_713":previous.rows(previous.LEGACY[0],previous.LEGACY[1],"legacy_713")}
 for model,(choice,tok,doc) in selected.items():
  teacher,teacher_doc=originals[model]
  for split,rs in panels.items():
   score=previous.measures(tok,doc,teacher,teacher_doc,
       [x["text"] for x in rs],*control,bootstrap=True)
   models_out[model].setdefault("REUSED_EXPLORATORY_diagnostics",{})[split]=score
   print("REUSED_EXPLORATORY_SCORE",json.dumps({
      "model":model,"split":split,"selected":choice,
      "Cs":round(score["C_s"],6),
      "Cs_delta_historical_pp":round(100*score["C_s_delta_vs_historical"],4),
      "compression_ratio":round(score["compression_ratio_vs_historical"],6)},sort_keys=True),flush=True)
 oldmask=os.umask(0o077)
 try:
  args.out.mkdir(parents=True,mode=0o700)
 finally:
  os.umask(oldmask)
 pins={}
 for model,(choice,tokenizer,doc) in selected.items():
  path=args.out/(model+"_NATIVE_PIECE_ASCII16K_UNTRAINED.tokenizer.json")
  with path.open("x",encoding="utf8") as f:
   json.dump(doc,f,sort_keys=True,ensure_ascii=False)
   f.write("\n")
  if Tokenizer.from_file(str(path)).get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("Candidate native serialization width changed")
  pins[model]=sha(path)
  models_out[model]["new_student_tokenizer_sha256"]=pins[model]
 if len(set(pins.values()))!=4:
  raise ValueError("Four model-specific student artifacts are not distinct")
 report={
    "schema":"tensor64-four-active-model-teacher-native-piece-corpus-BPE-v2",
    "source_manifest_sha256":SOURCE_SPEC_OLD,
    "preregistered_plan_sha256":sha(HERE/"PLAN.md"),
    "teacher_native_original_sha256":{k:v[1] for k,v in STUDENTS.items()},
    "student_tokenizer_artifact_SHA256":pins,
    "study_design_train_docs":len(train),"study_design_tune_docs":len(tune),
    "diagnostic_roles_reused_after_version1":True,
    "fresh_heldout_certification":False,
    "source_training_authorized":False,
    "GPU_used":False,"real_teacher_native_logits_used":False,
    "trained_student_embeddings_or_head":False,
    "old_frozen_ultra_is_only_historical_comparison":True,
    "optimization_profiles":list(PROFILES),
    "source_per_document_pieces_cap":PIECES_CAP,
    "source_original_native_piece_training":True,
    "models":models_out,
    "elapsed_seconds":time.monotonic()-start,
    "retention":"Preserve original source/outputs until at least 2026-11-30",
    "limitations":[
      "These students are NEW BPEs trained on native teacher-emitted pieces, not teacher subset/BPE prefix; use exact general-case teacher scoring",
      "Model-specific domain weights are assumptions, not actual posterior-quality measurements",
      "Web and Wikipedia diagnostics reused from v1 are exploratory and cannot justify promotion",
      "Student weights need separate initialization and clean licensed train/lockbox datasets",
      "No GPU/teacher weights/real model logits or student quality trained"
    ]}
 out=args.out/"FOUR_ACTIVE_TEACHER_NATIVE_PIECE_BPE_EXPLORATORY_V2.json"
 with out.open("x",encoding="utf8") as f:
  json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
  f.write("\n")
 if json.loads(out.read_text(encoding="utf8"))!=report:
  raise IOError("Output source/scoped result readback drift")
 print("FOUR_TEACHER_NATIVE_PIECE_STUDENTS_V2_OK",json.dumps({
    "aggregate_sha256":sha(out),
    "candidate_sha256":pins,
    "chosen":{model:rec["chosen_variant_frozen_before_reused_diagnostics"]
              for model,rec in models_out.items()},
    "elapsed_seconds":round(report["elapsed_seconds"],1),
    "role":"RESEARCH_ONLY_REUSED_EXPLORATORY",
    "gpu_used":False},sort_keys=True),flush=True)


if __name__=="__main__":
 main()
