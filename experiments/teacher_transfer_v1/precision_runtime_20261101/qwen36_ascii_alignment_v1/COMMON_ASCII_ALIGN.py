"""Common ASCII-only tokenization fit of Qwen3.6 vs prior teacher candidates.

Exactly the existing source-qualified 713 ASCII train-role diagnostic excerpts,
including 567 design and 146 diagnostic-holdout examples, are used for *all*
candidate tokenizers. No CJK/non-ASCII text, teacher weights, GPU inference,
training or private raw text leaves the source host.

Measures:
 boundary coverage = aligned student ENDs / student ENDs
 teacher ends kept = aligned ENDs / teacher ENDs
 occurrence exact = teacher emitted piece bytes in student's ordinary vocab
 vocab overlap = distinct ordinary student piece bytes in teacher vocab
 *Never* treats those counts as teacher softmax probability mass.
"""
from __future__ import annotations
import hashlib,itertools,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(r"F:\Tensor64-TeacherEval\TOKENIZER_COMPARISON_ASCII_20261101")
RUN=ROOT/"QWEN36_CHECK_V1"
OUT=RUN/"COMMON_ASCII_713_ALIGNED_COMPARISON_V1.json"
CORPUS=ROOT/"ascii_only_train_role_713.jsonl"
CORPUS_SHA="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
GROOT=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101\TOKENIZERS_AND_TEMPLATES_V1")
PATHS={
 "Qwen3.6-35B-A3B":RUN/"Official"/"tokenizer.json",
 "Groot-19B-A3B":GROOT/"Groot_BF16"/"tokenizer.json",
 "Qwen3.8-27B":Path(r"F:\Tensor64-TeacherModels\Qwen3.8-27B-native-tokenizer-1d4bf0f2\tokenizer.json"),
 "Nemotron3.5-Lightning":GROOT/"Nemotron_3_5_BF16"/"tokenizer.json",
 "LFM2.5-8B":ROOT/"LFM25_8B"/"tokenizer.json",
 "Ling3.0-tiny":ROOT/"Ling3tiny"/"tokenizer.json",
 "Ultra16K":Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json"),
}
EXPECTED={
 "Qwen3.6-35B-A3B":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
 "Groot-19B-A3B":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
 "Qwen3.8-27B":"0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
 "Nemotron3.5-Lightning":"623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
 "LFM2.5-8B":"695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41",
 "Ling3.0-tiny":"40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60",
 "Ultra16K":"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
}
SEED=20261101
BOOTS=5000

def sha(path:Path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()

# Hugging Face / GPT-2 ByteLevel inverse
bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
cs=bs[:]
n=0
for b in range(256):
 if b not in bs:
  bs.append(b);cs.append(256+n);n+=1
INV=dict(zip(map(chr,cs),bs))
assert len(INV)==256 and set(INV.values())==set(range(256))

def piece_bytes(piece):
 try:return bytes(INV[ch] for ch in piece)
 except KeyError:return None

def vocab_bytes(doc):
 added={int(t["id"]) for t in doc.get("added_tokens",[])}
 v=doc["model"]["vocab"]
 return {p for glyph,i in v.items() if i not in added if (p:=piece_bytes(glyph)) and p}

def tokenize_exact(tokenizer,doc,s):
 e=tokenizer.encode(s,add_special_tokens=False)
 control_ids={int(row["id"]) for row in doc.get("added_tokens",[])}
 if any(tid in control_ids for tid in e.ids):return None,"native_special"
 raw=[]
 for tid in e.ids:
  glyph=tokenizer.id_to_token(tid)
  b=piece_bytes(glyph) if glyph is not None else None
  if b is None or not b:return None,"non_bytelevel_piece"
  raw.append(b)
 expected=s.encode("ascii")
 if b"".join(raw)!=expected:return None,"roundtrip_not_exact"
 if tokenizer.decode(e.ids,skip_special_tokens=False)!=s:return None,"decode_not_exact"
 return raw,None

def boot_ratio(x,y,seed=SEED):
 x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
 if x.shape!=y.shape or len(y)<2 or np.any(y<=0):raise ValueError("invalid count vectors for bootstrap")
 rng=np.random.default_rng(seed)
 idx=rng.integers(0,len(y),size=(BOOTS,len(y)),endpoint=False)
 a=x[idx].sum(axis=1);b=y[idx].sum(axis=1)
 vals=a/b
 return [float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))]

def aggregate(records,keys):
 group=[records[k] for k in keys]
 if not group:raise ValueError("empty ASCII analysis split")
 s=np.asarray([r["s"] for r in group],dtype=np.float64)
 t=np.asarray([r["t"] for r in group],dtype=np.float64)
 a=np.asarray([r["aligned"] for r in group],dtype=np.float64)
 occ=np.asarray([r["occ"] for r in group],dtype=np.float64)
 occbytes=np.asarray([r["occbytes"] for r in group],dtype=np.float64)
 bytes_=np.asarray([r["bytes"] for r in group],dtype=np.float64)
 return {
  "docs":len(group),"ASCII_bytes":int(bytes_.sum()),
  "Ultra_student_tokens":int(s.sum()),
  "teacher_tokens":int(t.sum()),
  "aligned_shared_endpoints":int(a.sum()),
  "boundary_coverage":float(a.sum()/s.sum()),
  "boundary_coverage_boot95":boot_ratio(a,s),
  "teacher_end_retention":float(a.sum()/t.sum()),
  "teacher_end_retention_boot95":boot_ratio(a,t),
  "teacher_occurrence_exact_student_piece":float(occ.sum()/t.sum()),
  "teacher_occurrence_exact_boot95":boot_ratio(occ,t),
  "teacher_occurrence_exact_bytes":float(occbytes.sum()/bytes_.sum()),
  "teacher_tokens_per_Ultra_token":float(t.sum()/s.sum()),
  "ASCII_bytes_per_teacher_token":float(bytes_.sum()/t.sum()),
  "ASCII_bytes_per_Ultra_token":float(bytes_.sum()/s.sum()),
 }
def main():
 if OUT.exists():raise FileExistsError("create-only CPU analysis receipt exists")
 if sha(CORPUS)!=CORPUS_SHA:raise RuntimeError("ASCII source-role excerpt hash changed")
 sources={}
 for name,path in PATHS.items():
  if sha(path)!=EXPECTED[name]:raise RuntimeError("tokenizer source drift "+name)
  sources[name]=json.loads(path.read_text(encoding="utf8"))
 # Establish whether new Qwen3.6 shares more than just piece strings.
 q=sources["Qwen3.6-35B-A3B"];g=sources["Groot-19B-A3B"];q38=sources["Qwen3.8-27B"]
 exact_qwen_groot=(q==g)
 qwen38_core_match=(q38["model"]==q["model"])
 qwen38_pretok_match=(q38.get("pre_tokenizer")==q.get("pre_tokenizer"))
 qwen38_norm_match=(q38.get("normalizer")==q.get("normalizer"))
 qwen38_decode_match=(q38.get("decoder")==q.get("decoder"))
 if not exact_qwen_groot:raise RuntimeError("Qwen3.6 actually differs from Groot: investigate")
 tokens={name:Tokenizer.from_file(str(PATHS[name])) for name in PATHS if name!="Groot-19B-A3B"}
 # Treat Groot alias as exact tokenizer. No point repeating identical model geometry.
 tokens["Groot-19B-A3B"]=tokens["Qwen3.6-35B-A3B"]
 sv=vocab_bytes(sources["Ultra16K"])
 vocabulary={}
 for name,doc in sources.items():
  tv=vocab_bytes(doc)
  vocabulary[name]={
   "student_ordinary_piece_bytes_in_teacher":len(sv&tv),
   "student_ordinary_piece_bytes_total":len(sv),
   "student_vocab_piece_overlap":len(sv&tv)/len(sv),
   "teacher_ordinary_piece_count":len(tv),
   "tokenizer_sha256":EXPECTED[name],
   "teacher_added_specials":len(doc.get("added_tokens",[])),
  }
 rows=[json.loads(line) for line in CORPUS.read_text(encoding="utf8").splitlines() if line.strip()]
 if len(rows)!=713:raise ValueError("original exact ASCII 713 subset changed")
 if sum(x["diagnostic_split"]=="design" for x in rows)!=567:raise ValueError("design split changed")
 if sum(x["diagnostic_split"]=="holdout" for x in rows)!=146:raise ValueError("diagnostic holdout changed")
 if any(not isinstance(x["text"],str) or not x["text"].isascii()
        or x["source_role"]!="train" for x in rows):
  raise ValueError("new cohort contains non-ASCII or non-train role")
 accepted=[]
 rejected={}
 for idx,row in enumerate(rows):
  s=row["text"];x={}
  for name,tok in tokens.items():
   parsed,reason=tokenize_exact(tok,sources[name],s)
   if reason:x[name]=(None,reason)
   else:x[name]=(parsed,None)
  if any(reason is not None for tokens_,reason in x.values()):
   reasons={name:reason for name,(arr,reason) in x.items() if reason}
   rejected[str(idx)]=reasons
   continue
  accepted.append((row,x))
 if len(accepted)<int(len(rows)*.99):
  raise ValueError(f"common strict byte-exact panel too small: {len(accepted)}/713")
 print("COMMON_PANEL_CHECK",json.dumps({"eligible_docs":len(rows),"comparable_docs":len(accepted),
  "excluded_docs":len(rejected),"excluded_reason_counts":{
   reason:sum(reason in rr.values() for rr in rejected.values())
   for reason in {"native_special","non_bytelevel_piece","roundtrip_not_exact","decode_not_exact"}
  },"test_panel_ascii_only":True}),flush=True)
 measurements={}
 for name in tokens:
  if name=="Ultra16K":continue
  per=[]
  for row,x in accepted:
   text=row["text"];s=x["Ultra16K"][0];t=x[name][0]
   if sum(map(len,s))!=len(text) or sum(map(len,t))!=len(text):
    raise ValueError("byte cardinality mismatch")
   st_end=set(itertools.accumulate(len(piece) for piece in s))
   t_end=set(itertools.accumulate(len(piece) for piece in t))
   if len(st_end)!=len(s) or len(t_end)!=len(t):
    raise RuntimeError("duplicate emitted byte endpoint")
   aligned=len(st_end&t_end)
   occ=sum(piece in sv for piece in t)
   occb=sum(len(piece) for piece in t if piece in sv)
   per.append(dict(split=row["diagnostic_split"],s=len(s),t=len(t),
    aligned=aligned,occ=occ,occbytes=occb,bytes=len(text)))
  subsets={
    "all":list(range(len(per))),
    "design":[i for i,r in enumerate(per) if r["split"]=="design"],
    "holdout":[i for i,r in enumerate(per) if r["split"]=="holdout"]
  }
  stats={k:aggregate(per,idxs) for k,idxs in subsets.items()}
  measurements[name]={"groups":stats,"vocab":vocabulary[name]}
  print("COMMON_ASCII_ALIGNMENT",json.dumps({
    "teacher":name,"vocab_overlap":vocabulary[name]["student_vocab_piece_overlap"],
    "full":{k:stats["all"][k] for k in ("docs","boundary_coverage","teacher_end_retention",
      "teacher_occurrence_exact_student_piece","teacher_occurrence_exact_bytes",
      "teacher_tokens_per_Ultra_token")},
    "heldout":{k:stats["holdout"][k] for k in ("docs","boundary_coverage","teacher_end_retention",
      "teacher_occurrence_exact_student_piece","teacher_tokens_per_Ultra_token")}
  },sort_keys=True),flush=True)
 # For the exact same Ultra student's token positions, bootstrap the paired
 # boundary-alignment *difference* across matched documents, not two
 # independent model sample CIs.
 diff={}
 q_rows=measurements["Qwen3.6-35B-A3B"]
 n_rows=measurements["Nemotron3.5-Lightning"]
 for subset in ("all","holdout"):
  # derive source role denominators after rejection by re-encoding only two
  # teachers in the exact same order; preserve common panel.
  a=[];b=[];den=[]
  for row,x in accepted:
   if subset=="holdout" and row["diagnostic_split"]!="holdout":continue
   se=set(itertools.accumulate(map(len,x["Ultra16K"][0])))
   qe=set(itertools.accumulate(map(len,x["Qwen3.6-35B-A3B"][0])))
   ne=set(itertools.accumulate(map(len,x["Nemotron3.5-Lightning"][0])))
   a.append(len(se&qe));b.append(len(se&ne));den.append(len(se))
  v=np.array(a,dtype=float)-np.array(b,dtype=float)
  den=np.array(den,dtype=float)
  mean=float(v.sum()/den.sum())
  diff[subset]={
   "Qwen36_minus_Nemotron_student_end_coverage":mean,
   "paired_doc_boot95":boot_ratio(v,den,seed=SEED),
   "Qwen36_wins_on_docs":int(np.sum(v>0)),
   "Nemotron_wins_on_docs":int(np.sum(v<0)),
   "tied_docs":int(np.sum(v==0)),
  }
  print("PAIRED_ASCII_QWEN36_MINUS_NEMOTRON",json.dumps({"subset":subset,**diff[subset]}),flush=True)
 report={
  "schema":"tensor64-all-teachers-common-ASCII-713-source-exact-alignment-v1",
  "source_role":"prior original 1,920 train-only excerpts filtered to ASCII-only",
  "source_file_sha256":CORPUS_SHA,
  "all_input_excerpts_ASCII":True,"none_contains_CJK":True,
  "candidate_student":"existing Ultra Lightning-derived 16,384 token model, unchanged",
  "candidate_student_sha256":EXPECTED["Ultra16K"],
  "original_source_713":len(rows),"common_strictly_comparable":len(accepted),
  "excluded_source_rows_count":len(rejected),
  "excluded_source_reason_counts":{
   reason:sum(reason in rr.values() for rr in rejected.values())
   for reason in {"native_special","non_bytelevel_piece","roundtrip_not_exact","decode_not_exact"}
  },
  "measures":measurements,"Qwen36_v_Groot_byte_for_byte_same":exact_qwen_groot,
  "Qwen38_same_ordinary_BPE_model_as_Qwen36":qwen38_core_match,
  "Qwen38_same_pretokenizer":qwen38_pretok_match,
  "Qwen38_same_normalizer":qwen38_norm_match,
  "Qwen38_same_decoder":qwen38_decode_match,
  "Qwen36_vs_Nemotron_paired_differences":diff,
  "bootstrap_draws":BOOTS,"bootstrap_seed":SEED,
  "method":"teacher/student byte-end intersection, exact emitted-byte teacher-occurrence membership, vocabulary membership; source-trained ASCII 713",
  "historical_method":"extends tokenizer_compat_v3.py byte-boundary and occurrence definitions on a single source-locked English-only panel",
  "uncertainty":"bootstrap conditional on these source-role excerpts, NOT general-model-quality evidence",
  "source_training_approved":False,
  "student_CE_KD_comparison_performed":False,
  "new_GPU_inference":False,
  "no_raw_text_or_token_ids_in_report":True,
  "retention":"preserve aggregate and private source through Nov 30 2026"
 }
 with OUT.open("x",encoding="utf8") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(OUT.read_text(encoding="utf8"))!=report:raise IOError("readback drift")
 print("QWEN36_COMMON_ASCII_RESULT",json.dumps({"SHA256":sha(OUT),
  "Qwen36_is_Groot":exact_qwen_groot,"Qwen38_core_matches":qwen38_core_match,
  "all_paired_delta":diff["all"],"heldout_paired_delta":diff["holdout"],
  "GPU_used":False}),flush=True)
if __name__=="__main__":main()
