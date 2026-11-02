"""Source-grouped original teacher tokenizer geometry vs frozen Ultra16K.

Private Mac CPU-only, source-pinned. Never outputs raw corpus, text, token IDs,
or model weights. Compares native teacher end boundaries on identical ASCII
examples; it does NOT estimate probability mass or teacher/student quality.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ascii16k_constrained_v1"))
import run as earlier
PRIV=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
PUBLIC=PRIV/"distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1"
TEACHERS=PRIV/"distillation_tokenizer_20261022/teacher_landscape_20261023/downloads"
PANEL=PRIV/"distillation_tokenizer_20261022/lineage_ascii_v2"
LEGACY=PRIV/"distillation_tokenizer_20261022/ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
STUDENT=PRIV/"ultra16k_native_20261030_v3/direct/tokenizer.json"
MODELS={
 "Ultra16K": (STUDENT,"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
 "LFM2.5_8B_POST": (Path("/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/lfm-post/tokenizer.json"),
     "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
 "LFM2.5_24B_POST": (PUBLIC/"LFM2.5_24B_POST.tokenizer.json",
     "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
 "LFM2.5_24B_BASE": (PUBLIC/"LFM2.5_24B_BASE.tokenizer.json",
     "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"),
 "LFM2_24B_OLDER": (PUBLIC/"LFM2_24B_OLDER.tokenizer.json",
     "2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da"),
 "Nemotron3.5": (TEACHERS/"nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
     "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"),
 "Qwen3.6_Groot": (TEACHERS/"qwen3.6-35B-A3B/tokenizer.json",
     "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
 "Ling3tiny": (PUBLIC/"Ling3tiny_ORIGINAL.tokenizer.json",
     "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"),
}
PINNED={
 "public_receipt":"f7f77f17bfcd2e592d59a24bd0b6f23aa35aed63dc3b7c2cd432f3c88f19c14c",
 "structural_identity":"6ac01734af9fe67b8a45aa985bb0c47ec6644feff7af285d78c278c30fa41481",
 "panel_manifest":"b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831",
 "legacy":"d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00",
}
TESTS=(
 "Hello, world!", "It's not too late. We're ready.", "U.S. dollars: $1,234.56.",
 "source_code = foo_bar(42)", "GET /v1/logs?limit=5&since=24h",
 "{\"ok\": true, \"model\": \"LFM2.5\", \"value\": 3.14}",
 "    def function(x):\n        return x + 1\n",
 "Numbers: 0 123 4567890 1e-12", "UTF-8 in JSON: \\u4e2d \\u6587",
 "N64 RDRAM is 4 MiB. Expansion Pak raises it to 8 MiB.",
 "A\nB\r\nC\tD", "<|end|> textual source?",
 "Hello\\nWorld", "https://example.com/a?b=c&d=e",
 "   spaces  and  tabs\t"
)
SEED=20261102
BOOT=5000

def sha(p:Path):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for part in iter(lambda:f.read(1<<20),b""):
   h.update(part)
 return h.hexdigest()

def verify_sources():
 for name,(p,want) in MODELS.items():
  if not p.is_file() or sha(p)!=want:
   raise ValueError("Tokenizer not source-pinned: "+name)
 if sha(PUBLIC/"PUBLIC_TOKENIZERS_RECEIPT.json")!=PINNED["public_receipt"]:
  raise ValueError("Public original tokenizer source provenance drift")
 if sha(PUBLIC/"STRUCTURAL_IDENTITIES_V1.json")!=PINNED["structural_identity"]:
  raise ValueError("Original model-family metadata identity changed")
 if sha(PANEL/"PANEL_MANIFEST_V2.json")!=PINNED["panel_manifest"]:
  raise ValueError("Private panel source manifest drift")
 if sha(LEGACY)!=PINNED["legacy"]:
  raise ValueError("Old train-role source drift")

def panels():
 root=json.loads((PANEL/"PANEL_MANIFEST_V2.json").read_text(encoding="utf8"))
 if root["source_train_role_authorized"] is not False or root["semantic_disjoint_certified"] is not False:
  raise ValueError("Training role/semantic cleanliness unexpectedly changed")
 out={}
 for role in ("webdomain_diagnostic","wikipedia_diagnostic"):
  loc=PANEL/(role+".jsonl")
  if sha(loc)!=root["panels"][role]["sha256"]:raise ValueError("Original diagnostic split hash drift")
  rows=[json.loads(line) for line in loc.read_text(encoding="utf8").splitlines() if line.strip()]
  if len(rows)!=root["panels"][role]["documents"]:
   raise ValueError("Diagnostic document count changed")
  if any(x.get("diagnostic_split")!=role or x.get("source_role")!="research_only_tokenizer" or
         not isinstance(x.get("text"),str) or not x["text"].isascii() for x in rows):
   raise ValueError("Bad source role or ASCII input")
  out[role]=[x["text"] for x in rows]
 legacy=[json.loads(line) for line in LEGACY.read_text(encoding="utf8").splitlines() if line.strip()]
 if len(legacy)!=713 or any(r["source_role"]!="train" or not r["text"].isascii() for r in legacy):
  raise ValueError("Legacy source count/role changed")
 out["legacy_713"]=[r["text"] for r in legacy]
 return out

def local_bytes(tok,doc,text):
 # Runs original source tokenizer, not a modified student tokenizer.
 # Tokens must be byte-exact under the original ByteLevel mapping.
 return earlier.encode_exact(tok,doc,text)

def stat(a):
 n_s=sum(x["S"] for x in a)
 n_t=sum(x["T"] for x in a)
 aligned=sum(x["A"] for x in a)
 occur=sum(x["O"] for x in a)
 nb=sum(x["bytes"] for x in a)
 return {
  "docs":len(a),
  "ASCII_bytes":nb,
  "student_tokens":n_s,
  "teacher_tokens":n_t,
  "aligned_offsets":aligned,
  "student_boundary_coverage_Cs":aligned/n_s,
  "teacher_boundary_retention_Ct":aligned/n_t,
  "exact_teacher_piece_occurrence_Ot":occur/n_t,
  "teacher_tokens_per_student_token":n_t/n_s,
  "bytes_per_teacher_token":nb/n_t,
  "bytes_per_student_token":nb/n_s
 }

def bootstrap_delta(rows,baseline,seed):
 if not rows:return None
 count=len(rows)
 s=np.asarray([x["S"] for x in rows],dtype=np.float64)
 o=np.asarray([x["A"] for x in rows],dtype=np.float64)
 b=np.asarray([x["A"] for x in baseline],dtype=np.float64)
 if any(x["S"]!=y["S"] for x,y in zip(rows,baseline)):
  raise ValueError("Student boundaries unexpectedly varied by teacher")
 rng=np.random.default_rng(seed)
 vals=[]
 for _ in range(0,BOOT,100):
  ix=rng.integers(0,count,(100,count))
  delta=(o[ix].sum(axis=1)-b[ix].sum(axis=1))/s[ix].sum(axis=1)
  vals.extend(delta.tolist())
 return [float(x) for x in np.percentile(vals,[2.5,97.5])]

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 if a.out.exists():
  raise FileExistsError("Never overwrite private research output")
 start=time.monotonic()
 verify_sources()
 corpus=panels()
 docs={}
 toks={}
 for name,(path,want) in MODELS.items():
  docs[name]=json.loads(path.read_text(encoding="utf8"))
  toks[name]=Tokenizer.from_file(str(path))
 fixtures={}
 for name,tok in toks.items():
  counts=Counter()
  for text in TESTS:
   if not text.isascii():raise AssertionError("Fixture must be ASCII")
   try:
    _=local_bytes(tok,docs[name],text)
    counts["pass"]+=1
   except ValueError:
    counts["failed_roundtrip_or_control"]+=1
  fixtures[name]=dict(counts)
 report={}
 u_ordinary=earlier.ordinary_vocab_bytes(docs["Ultra16K"])
 for split,lines in corpus.items():
  failures=Counter()
  paired={name:[] for name in MODELS if name!="Ultra16K"}
  # Same-source denominator across all teachers; qualified common rows only
  # to avoid comparisons with moving text/row distributions.
  for text in lines:
   try:
    up=local_bytes(toks["Ultra16K"],docs["Ultra16K"],text)
   except ValueError:
    failures["Ultra16K"]+=1
    continue
   native={}
   malformed=False
   for name in paired:
    try:
     native[name]=local_bytes(toks[name],docs[name],text)
    except ValueError:
     failures[name]+=1
     malformed=True
   if malformed:
    failures["excluded_from_common"]+=1
    continue
   S=earlier.endpoints(up)
   # C_s = fraction of student token ends shared with teacher ends.
   for name,pieces in native.items():
    aligned=len(S & earlier.endpoints(pieces))
    paired[name].append({"S":len(up),"T":len(pieces),"A":aligned,
                         "O":sum(piece in u_ordinary for piece in pieces),
                         "bytes":len(text)})
  common_n=len(next(iter(paired.values())))
  if common_n<0.95*len(lines):
   raise ValueError("Too many candidates incompatible with same-source ASCII corpus: "+str(dict(failures)))
  # Controls are constructed by exactly the same source doc+Ultra student
  # denominators; duplicate LFM8 and LFM24post are independently checked.
  if paired["LFM2.5_8B_POST"]!=paired["LFM2.5_24B_POST"]:
   raise ValueError("Byte-identical posttrained tokenizer emitted different geometry")
  model={}
  for i,(name,rows) in enumerate(paired.items()):
   model[name]=stat(rows)
   if name!="LFM2.5_8B_POST":
    model[name]["paired_boot95_Cs_delta_vs_LFM2_5_8B_post"]=bootstrap_delta(
          rows,paired["LFM2.5_8B_POST"],SEED+i)
    model[name]["Cs_delta_vs_LFM2_5_8B_post"]=(
         model[name]["student_boundary_coverage_Cs"] -
         stat(paired["LFM2.5_8B_POST"])["student_boundary_coverage_Cs"])
  report[split]={"source_total":len(lines),
                 "source_matched_common_rows":common_n,
                 "source_exclusion_metadata":dict(failures),
                 "by_teacher":model}
  print("FAMILY_PANEL",json.dumps({"split":split,"common_docs":common_n,
       "C_s":{name:round(row["student_boundary_coverage_Cs"],6)
              for name,row in model.items()},
       "teacher_tokens_per_student":{name:round(row["teacher_tokens_per_student_token"],5)
              for name,row in model.items()},
       "failed":dict(failures)},sort_keys=True),flush=True)
 result={
  "schema":"tensor64-original-lfm24-and-all4-teachers-ascii-diagnostics-v1",
  "source":"PRIVATE_RESEARCH_ONLY_AND_TRAIN_ROLE_DIAGNOSTIC",
  "frozen_inputs":{name:h for name,(p,h) in MODELS.items()},
  "official_public_model_revisions":json.loads((PUBLIC/"PUBLIC_TOKENIZERS_RECEIPT.json").read_text())["models"],
  "legacy_sha256":PINNED["legacy"],
  "panel_manifest_sha256":PINNED["panel_manifest"],
  "source_family_disjoint_by_recorded_group_not_semantic":True,
  "source_training_authorized":False,"GPU_used":False,
  "teacher_model_inference_used":False,
  "bootstrap_draws":BOOT,"bootstrap_seed":SEED,
  "control_fixture_roundtrip_counts":fixtures,
  "cohorts":report,
  "results_only_aggregate":True,
  "wall_seconds":time.monotonic()-start,
  "limitations":[
    "Native teacher tokenizer byte geometry, not semantic teacher quality, logit projection or KD",
    "No guarantee source-level semantic disjointness beyond recorded source groups",
    "LFM24 model weights never loaded, hardware fit unmeasured",
    "Any samples with a source-native special token or non-byte-level glyph are excluded from a shared denominator",
    "One ByteLevel byte base is necessary for Unicode; international learned pieces are forbidden only in new student designs"
  ]}
 import os
 old=os.umask(0o077)
 try:
  a.out.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
 finally:
  os.umask(old)
 with a.out.open("x",encoding="utf8") as f:
  json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
  f.write("\n")
 if json.loads(a.out.read_text(encoding="utf8"))!=result:
  raise ValueError("Private aggregate report readback differed")
 print("FAMILY_EVAL_OK",json.dumps({"report_sha256":sha(a.out),
     "seconds":round(result["wall_seconds"],2),"cohorts":{k:v["source_matched_common_rows"] for k,v in report.items()},
     "roundtrip_fixtures":fixtures},sort_keys=True))
if __name__=="__main__":
 main()
