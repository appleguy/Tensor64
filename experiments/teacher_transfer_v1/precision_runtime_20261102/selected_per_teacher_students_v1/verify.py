"""Independently verify four selected, distinct, untrained source-pinned students."""
import argparse,hashlib,json,sys
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"precision_runtime_20261101/ascii16k_constrained_v1"))
import run as helper
PIN="0519ae42d44dee7bbd27ce1b9058bac01428ad93d1896a1c9887e8290fccdf59"
EXPECTED={
 "Nemotron35":("piece_v2","e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f"),
 "Groot19":("merge_v1","8c24ad57ada7266a791820ce331179fc3d0a878c3099e053bd8f7de3bb454562"),
 "Qwen36":("merge_v1","52f9e8fdf685489f45361764e0852de03b42f384f8e189e0b0274a62fa4abb86"),
 "LingTiny":("merge_v1","00ae7fd36781616d4b4bfb5da7aeb1f859e9538e8eaebbc49bba8d2293ab7a62"),
}
OLD="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--dir",type=Path,required=True)
 args=ap.parse_args()
 source=args.dir/"FOUR_SELECTED_STUDENTS_AGGREGATE_V1.json"
 if sha(source)!=PIN:raise ValueError("Selected source-only receipt SHA changed")
 d=json.loads(source.read_text(encoding="utf8"))
 if (d["selected_model_count"] if "selected_model_count" in d else len(d["selected"]))!=4:
  raise ValueError("Four model student candidates not present")
 if (d["source_design_train_docs"]!=20499 or d["design_source_group_tune_docs"]!=2331 or
     d["GPU_used"] is not False or d["student_model_weights_trained"] is not False or
     d["student_source_rights_authorized"] is not False or
     d["posthoc_cross_method_selection_exploratory"] is not True):
  raise ValueError("Source roles/owner gates invalid")
 if set(d["selected"])!=set(EXPECTED):raise ValueError("Missing model student")
 if len({s for _,s in EXPECTED.values()})!=4 or OLD in {s for _,s in EXPECTED.values()}:
  raise ValueError("Frozen student returned as final")
 selected={}
 for model,(method,pin) in EXPECTED.items():
  x=d["selected"][model]
  p=args.dir/(model+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  if sha(p)!=pin or x["source_candidate_sha256"]!=pin or x["method"]!=method:
   raise ValueError("Selected untrained model artifact/algorithm mismatch")
  tok=Tokenizer.from_file(str(p))
  doc=json.loads(p.read_text(encoding="utf8"))
  helper.validate_child(doc,doc["model"]["merges"],
       set(doc["model"]["vocab"])-{helper.EOS,helper.PAD})
  if tok.get_vocab_size(with_added_tokens=True)!=16384 or doc.get("normalizer") is not None:
   raise ValueError("Student special/normalizer/width drift")
  for test in ("a?b:c\n","é e\u0301","東京","🚀","A\x00B"):
   helper.encode_exact(tok,doc,test)
  if x["student_embedding_and_output_head_trained"] is not False or not x["selected_on_design_only"]:
   raise ValueError("Selected model was promoted beyond research")
  if x["design_score"]<max(x["other_method_design_scores"].values())-1e-8:
   raise ValueError("Selected method not highest on original design tuning")
  selected[model]={"source_method":method,"sha256":pin,
                   "design_score":x["design_score"]}
 print("FOUR_SELECTED_STUDENTS_INDEPENDENT_OK",json.dumps({
   "aggregate_sha256":sha(source),"selected":selected,
   "four_distinct_new_vocabs":True,
   "frozen_ultra_not_selected":True,"student_heads_untrained":True,
   "model_training_rights_not_promoted":True,"GPU_used":False},sort_keys=True))
if __name__=="__main__":main()
