"""Independent source-receipt, 16K vocabulary and aggregate arithmetic verifier.

Does not open raw private text. Run from Mac Pro private corpus venv.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
from tokenizers import Tokenizer

SOURCE_SHA="fdd27aa3aecb4a8fb0700fb0239d684a717a2d5477285b6354ba07eec2bb8727"
PANEL_SHA="b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831"
NAMES={"LingPreTokBPE","NemotronPreTokBPE","QwenGrootPreTokBPE"}
TEACHERS={"Ling","Nemotron","QwenGroot"}
SPLITS={"webdomain_diagnostic":1670,"wikipedia_diagnostic":2500,"legacy_713":713}
CANDIDATE_NAMES=NAMES|{"UltraControl","ArchivedBalancedBPE","ArchivedLFMPreTokBPE"}

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):
   h.update(block)
 return h.hexdigest()

def byte_inverter():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 u=bs[:]
 for x in range(256):
  if x not in bs:
   bs.append(x);u.append(256+len(u)-188)
 d=dict(zip(map(chr,u),bs))
 if set(d.values())!=set(range(256)):
  raise ValueError("Bytelevel base missing")
 return d

def verify():
 ap=argparse.ArgumentParser()
 ap.add_argument("--dir",type=Path,required=True)
 a=ap.parse_args()
 report=a.dir/"ACTIVE_TEACHER_ASCII16K_COMPARISON_V3.json"
 if sha(report)!=SOURCE_SHA:
  raise ValueError("Original result content changed")
 r=json.loads(report.read_text(encoding="utf8"))
 if (r["schema"]!="tensor64-active-teacher-native-pretokenizer-ASCII16K-v3" or
     r["source_train_role_authorized"] or
     r["semantic_disjointness_certified"] or r["GPU_used"] or
     not r["no_new_student_weights_trained"] or
     r["panels_sha256"]!=PANEL_SHA or r["bootstrap_draws"]!=2000):
  raise ValueError("Research-only provenance or bootstrap method drift")
 if set(r["new_student_tokenizers_SHA256"])!=NAMES:
  raise ValueError("Unexpected student native tokenizer variants")
 d=byte_inverter()
 for name,pin in r["new_student_tokenizers_SHA256"].items():
  token=a.dir/(name+"_ASCII16K_UNTRAINED.tokenizer.json")
  if sha(token)!=pin:
   raise ValueError("Source student candidate hash drift")
  model=json.loads(token.read_text(encoding="utf8"))
  vocab=model["model"]["vocab"]
  if len(vocab)!=16384 or set(vocab.values())!=set(range(16384)):
   raise ValueError("Student missing ID or special")
  if vocab.get("<|endoftext|>")!=0 or vocab.get("<|pad|>")!=1:
   raise ValueError("Student control ID mismatch")
  if len(model["added_tokens"])!=2 or model.get("normalizer") is not None:
   raise ValueError("Student source special/normalizer drift")
  base=set()
  learned=0
  for piece,idx in vocab.items():
   if idx in (0,1):continue
   try:
    raw=bytes(d[c] for c in piece)
   except KeyError:raise ValueError("Student has non ByteLevel glyph")
   if len(raw)==1:
    base.add(raw[0])
   else:
    learned+=1
    if any(b>=0x80 for b in raw):
     raise ValueError("Student merged non-ASCII raw bytes")
  if base!=set(range(256)) or learned!=16126 or len(model["model"]["merges"])!=16126:
   raise ValueError("ByteLevel bases or learned budget mismatch")
  if Tokenizer.from_file(str(token)).get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("HF runtime tokenizer wrong width")
 gates=r["research_gates"]
 checks={}
 for split,n in SPLITS.items():
  obs=r["outcomes"][split]
  if obs["documents"]!=n or set(obs["by_candidate"])!=CANDIDATE_NAMES:
   raise ValueError("Wrong source panel denominator or candidate")
  for candidate,teacher_m in obs["by_candidate"].items():
   if set(teacher_m)!=TEACHERS:
    raise ValueError("Missing active teacher family")
   for teacher,p in teacher_m.items():
    if not (p["source_documents"]==n and p["ascii_bytes"]==obs["ascii_bytes"]
            and 0<=p["shared_byte_end_positions"]<=min(p["student_tokens"],p["teacher_tokens"])):
     raise ValueError("Source doc/byte-offset arithmetic drift")
    if abs(p["C_s"]-p["shared_byte_end_positions"]/p["student_tokens"])>1e-12:
     raise ValueError("C_s arithmetic drift")
    if abs(p["C_t"]-p["shared_byte_end_positions"]/p["teacher_tokens"])>1e-12:
     raise ValueError("C_t arithmetic drift")
    if abs(p["bytes_per_student_token"]-p["ascii_bytes"]/p["student_tokens"])>1e-12:
     raise ValueError("Compression arithmetic drift")
    if candidate!="UltraControl":
     ref=obs["by_candidate"]["UltraControl"][teacher]
     if abs(p["C_s_delta_vs_Ultra"]-(p["C_s"]-ref["C_s"]))>1e-12:
      raise ValueError("Wrong paired C_s delta")
     if abs(p["compression_ratio_vs_Ultra"]-
            p["bytes_per_student_token"]/ref["bytes_per_student_token"])>1e-12:
      raise ValueError("Wrong paired compression ratio")
     low,high=p["paired_boot95_C_s_delta_vs_Ultra"]
     if not low<=p["C_s_delta_vs_Ultra"]<=high:
      raise ValueError("Paired bootstrap excluded observed point estimate")
 for candidate,owner in (("NemotronPreTokBPE","Nemotron"),
                         ("QwenGrootPreTokBPE","QwenGroot"),
                         ("LingPreTokBPE","Ling")):
  failed_multi=[]
  failed_own=[]
  for split in ("webdomain_diagnostic","wikipedia_diagnostic"):
   for teacher,p in r["outcomes"][split]["by_candidate"][candidate].items():
    if p["compression_ratio_vs_Ultra"]<gates["min_compression_ratio_vs_Ultra"]:
     failed_multi.append(split+":compression")
     if teacher==owner:failed_own.append(split+":compression")
    if p["C_s_delta_vs_Ultra"]<gates["min_multi_teacher_Cs_delta"]:
     failed_multi.append(split+":"+teacher+":Cs")
    if teacher==owner and p["C_s_delta_vs_Ultra"]<gates["min_own_teacher_Cs_delta"]:
     failed_own.append(split+":"+teacher+":Cs")
  status=r["gate_results"][candidate]
  if (status["failed_multi"]!=sorted(set(failed_multi)) or
      status["failed_single"]!=sorted(set(failed_own)) or
      status["multi_teacher_structural_pass"]!=(not failed_multi) or
      status["own_teacher_structural_pass"]!=(not failed_own) or
      status["student_training_authorized"] is not False):
   raise ValueError("Predeclared gate recomputation mismatch")
  checks[candidate]={
    "multi_teacher_pass":status["multi_teacher_structural_pass"],
    "own_teacher_pass":status["own_teacher_structural_pass"]}
 print("ACTIVE_ASCII16K_INDEPENDENT_OK",json.dumps({
   "source_report_SHA256":sha(report),
   "candidate_count":len(NAMES),"source_panel_docs":SPLITS,
   "teacher_families":sorted(TEACHERS),
   "gates":checks,
   "private_text_opened":False,"GPU_used":False,
   "student_training_permitted":False
 },sort_keys=True))

if __name__=="__main__":
 verify()
