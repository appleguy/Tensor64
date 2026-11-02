"""Build full original-native-head byte-prefix bridges for ACTIVE teacher families.

Mac CPU-only, no model weights, no GPU, no C1 or student training.
All native added/special/output-head holes -> explicit residual, not EOS
until model-specific answer-end policy is signed separately.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time,math
from collections import Counter
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"precision_runtime_20261101"
sys.path.insert(0,str(OLD/"ascii16k_constrained_v1"))
import run as helper

BASE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
D=BASE/"distillation_tokenizer_20261022"
T=D/"teacher_landscape_20261023/downloads"
CUSTOM=D/"active_teacher_ascii_v3_run01"
LEGACY=D/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
LEGACY_PIN="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
NATIVE={
 "Nemotron":(T/"nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
             "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
             131072,[2,11],"NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
 "QwenGroot":(T/"qwen3.6-35B-A3B/tokenizer.json",
              "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
              248320,[248046,248044],"Qwen3.6-35B-A3B / Groot-19B-A3B"),
 "Ling":(D/"lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json",
         "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60",
         157184,[156895],"Ling-3.0-tiny"),
}
STUDENTS={
 "UltraControl":(BASE/"ultra16k_native_20261030_v3/direct/tokenizer.json",
                 "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
 "NemotronPreTokBPE":(CUSTOM/"NemotronPreTokBPE_ASCII16K_UNTRAINED.tokenizer.json",
                     "367268394f4c50f1854b12a5e24d124724909dbbd09e4e14f91ff1c7e5f37806"),
 "QwenGrootPreTokBPE":(CUSTOM/"QwenGrootPreTokBPE_ASCII16K_UNTRAINED.tokenizer.json",
                     "d2bc1670110001a525efbe297c7ecde3fe11f361c65ba5e5f3b54de7ee6c4d33"),
 "LingPreTokBPE":(CUSTOM/"LingPreTokBPE_ASCII16K_UNTRAINED.tokenizer.json",
                    "a781837a3737953278d2958f44a56d33fc8877eac7ff5e27e1f19f06d53f3891"),
}
ROOT=D/"active_teacher_adapters_v1"
STUDENT_WIDTH=16384
RESIDUAL=16384
EOS0=0
PAD1=1

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()


def verify_inputs():
 if sha(LEGACY)!=LEGACY_PIN:
  raise ValueError("Original 713-row source SHA changed")
 rows=[json.loads(line) for line in LEGACY.read_text(encoding="utf8").splitlines() if line.strip()]
 if len(rows)!=713 or any(r.get("source_role")!="train" or
       not isinstance(r.get("text"),str) or not r["text"].isascii() for r in rows):
  raise ValueError("Original source-role or ASCII panel drift")
 tok={};doc={}
 for name,(path,pin) in {**{k:(v[0],v[1]) for k,v in NATIVE.items()},**STUDENTS}.items():
  if not path.is_file() or sha(path)!=pin:
   raise ValueError("Original source/student tokenizer SHA drift: "+name)
  doc[name]=json.loads(path.read_text(encoding="utf8"))
  tok[name]=Tokenizer.from_file(str(path))
 for name in STUDENTS:
  d=doc[name]
  if len(d["model"]["vocab"])!=16384 or set(d["model"]["vocab"].values())!=set(range(16384)):
   raise ValueError("Student EOS/PAD + IDs changed")
  if d["model"]["vocab"].get(helper.EOS)!=0 or d["model"]["vocab"].get(helper.PAD)!=1:
   raise ValueError("Student reserved EOS/PAD changed")
  if name!="UltraControl":
   selected=set(d["model"]["vocab"])-{helper.EOS,helper.PAD}
   helper.validate_child(d,d["model"]["merges"],selected)
 return rows,tok,doc


def trie_for(student):
 specials={int(x["id"]) for x in student.get("added_tokens",[])}
 if specials!={0,1}:raise ValueError("Only EOS0 PAD1 in student")
 trie={}
 reverse={}
 for piece,idx in student["model"]["vocab"].items():
  if idx in specials:continue
  raw=helper.piece_bytes(piece)
  if not raw or raw in reverse:
   raise ValueError("Ambiguous/invalid student raw piece")
  reverse[raw]=int(idx)
  node=trie
  for byte in raw:node=node.setdefault(byte,{})
  if None in node:
   raise ValueError("Duplicate student leaf")
  node[None]=int(idx)
 if len(reverse)!=16382:raise ValueError("Missing student ordinary")
 for byte in range(256):
  if byte not in trie or None not in trie[byte]:
   raise ValueError("ByteLevel alphabet lacks base byte "+str(byte))
 return trie


def longest(trie,raw):
 node=trie
 found=None
 length=0
 for n,v in enumerate(raw,1):
  if v not in node:break
  node=node[v]
  if None in node:
   found=node[None];length=n
 return found,length


def build(source_doc,trie,width,stop_ids):
 source_vocab=source_doc["model"]["vocab"]
 specials={int(x["id"]):x["content"] for x in source_doc.get("added_tokens",[])}
 model_ids=set(source_vocab.values())
 if len(model_ids)!=len(source_vocab):
  raise ValueError("Duplicate original source native model IDs")
 if any(t<0 or t>=width for t in model_ids|set(specials)):
  raise ValueError("Original source ID exceeds full logits output width")
 if any(s not in specials for s in stop_ids):
  raise ValueError("Configured source stop ID missing from native specials")
 ids=[RESIDUAL]*width
 class_count=Counter()
 for piece,idx in source_vocab.items():
  if idx in specials:
   class_count["native_special_model_slot"]+=1
   continue
  raw=helper.piece_bytes(piece)
  if not raw:
   class_count["ordinary_not_ByteLevel_residual"]+=1
   continue
  chosen,length=longest(trie,raw)
  if chosen is None:
   class_count["ordinary_no_student_byteprefix_residual"]+=1
   continue
  if chosen<=PAD1 or chosen>=STUDENT_WIDTH:
   raise ValueError("Native ordinary output emitted student special")
  ids[idx]=chosen
  class_count["ordinary_exact" if length==len(raw) else "ordinary_teacher_longer"]+=1
 class_count["native_added_unique_IDS"]=len(specials)
 class_count["native_added_overlap_model_slots"]=len(set(specials)&model_ids)
 class_count["native_added_only_slots"]=len(set(specials)-model_ids)
 class_count["model_slot_total"]=len(model_ids)
 class_count["native_output_holes"]=width-len(model_ids|set(specials))
 class_count["source_special_and_unknown_residual_ids"]=sum(v==RESIDUAL for v in ids)
 class_count["student_PAD1_incoming_ids"]=sum(v==PAD1 for v in ids)
 class_count["student_EOS0_incoming_ids_without_policy"]=sum(v==EOS0 for v in ids)
 counts=np.bincount(np.asarray(ids,dtype=np.int32),minlength=RESIDUAL+1)
 class_count["student_ordinary_zero_inbound"]=int((counts[2:STUDENT_WIDTH]==0).sum())
 if (sum(class_count[k] for k in
       ("ordinary_exact","ordinary_teacher_longer","ordinary_no_student_byteprefix_residual",
        "ordinary_not_ByteLevel_residual","native_added_unique_IDS","native_output_holes"))!=width):
  raise ValueError("Original full native output classes not partitioned once")
 if ids[stop_ids[0]]!=RESIDUAL or class_count["student_PAD1_incoming_ids"] or class_count["student_EOS0_incoming_ids_without_policy"]:
  raise ValueError("Special token silent routing changed")
 return ids,class_count


def synthetic_mass(ids,width,stop_ids):
 np_ids=np.asarray(ids,dtype=np.int32)
 rng=np.random.default_rng(20261102+width)
 stats=[]
 for temp in (0.5,1.,2.):
  raw=rng.normal(loc=-2.,scale=3.,size=width).astype(np.float64)/temp
  p=np.exp(raw-raw.max())
  p/=p.sum(dtype=np.float64)
  q=np.bincount(np_ids,weights=p,minlength=STUDENT_WIDTH+1)
  if q.shape!=(STUDENT_WIDTH+1,) or q[PAD1]!=0 or q[EOS0]!=0 or abs(float(q.sum())-1)>5e-13:
   raise ValueError("Synthetic whole-native-head mass or PAD/EOS failure")
  stats.append({"temperature":temp,"source_sum":float(p.sum()),
                "target_sum":float(q.sum()),"explicit_residual":float(q[-1]),
                "student_PAD1_probability":float(q[1]),
                "student_EOS0_without_policy_probability":float(q[0])})
 # Native EOS must remain explicit uncertain/residual without signed policy.
 for spec in stop_ids[:1]:
  raw=np.full(width,-40.,dtype=np.float64);raw[spec]=20.
  p=np.exp(raw-raw.max());p/=p.sum()
  q=np.bincount(np_ids,weights=p,minlength=STUDENT_WIDTH+1)
  if q[-1]<.999999 or q[PAD1]!=0:
   raise ValueError("Native stop was wrongly supervised as student EOS or PAD")
 return stats


def evaluate_legacy(rows,tok,doc,maps):
 totals={}
 for source in NATIVE:
  source_id=tok[source]
  source_doc=doc[source]
  special={int(x["id"]) for x in source_doc.get("added_tokens",[])}
  names=list(STUDENTS)
  per={s:Counter() for s in names}
  for row in rows:
   text=row["text"]
   pieces=helper.encode_exact(source_id,source_doc,text)
   ids=source_id.encode(text,add_special_tokens=False).ids
   if len(ids)!=len(pieces):
    raise ValueError("Original source ID/piece count mismatch")
   for name in names:
    dest=maps[(source,name)]
    for original,raw in zip(ids,pieces):
     if original in special or dest[original]==RESIDUAL:
      per[name]["source_emission_unmapped"]+=1
      continue
     stud_doc=doc[name]
     # The 16K vocab lookup map is created once per model.
     per[name]["source_emission_mapped"]+=1
  totals[source]={name:dict(stat) for name,stat in per.items()}
 return totals


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--out",type=Path,required=True)
 opts=parser.parse_args()
 if opts.out.exists():
  raise FileExistsError("Create-only private bridge output")
 started=time.monotonic()
 rows,tok,doc=verify_inputs()
 tries={name:trie_for(doc[name]) for name in STUDENTS}
 pair_map={}
 info={}
 os.umask(0o077)
 opts.out.mkdir(parents=True,mode=0o700)
 for source,(_,pin,width,stop_ids,display) in NATIVE.items():
  src=doc[source]
  for student in STUDENTS:
   mapping,counts=build(src,tries[student],width,stop_ids)
   numeric=synthetic_mass(mapping,width,stop_ids)
   file=opts.out/(source+"_to_"+student+"_FIRSTHOP_PRIVATE.json")
   record={
    "schema":"tensor64-source-native-to-ASCII16K-firsthop-original-ids-v1",
    "teacher":source,"student":student,
    "source_native_tokenizer_sha256":pin,
    "source_output_width":width,
    "source_possible_answer_stop_ids":stop_ids,
    "source_stop_ids_mapped_to_residual_not_EOS_by_default":True,
    "source_to_student_or_residual":mapping,
    "student_native_tokenizer_sha256":STUDENTS[student][1],
    "student_output_width":STUDENT_WIDTH,"explicit_residual_id":RESIDUAL,
    "method":"Longest *one* student ByteLevel prefix of a *one* teacher native ordinary token; first-hop only",
    "source_ordinary_normalization_conditionality_unqualified":src.get("normalizer") is not None,
    "GPU_used":False,"model_native_logits_used":False,
    "student_training_authorized":False
   }
   with file.open("x",encoding="utf8") as f:
    json.dump(record,f,separators=(",",":"),sort_keys=True);f.write("\n")
   if json.loads(file.read_text(encoding="utf8"))["source_to_student_or_residual"]!=mapping:
    raise IOError("Private source mapping readback changed")
   pair_map[(source,student)]=mapping
   info.setdefault(source,{})[student]={
     "teacher_output_width":width,
     "teacher_source_original_tokenizer_SHA":pin,
     "teacher_possible_EOS_ids_no_automatic_route":stop_ids,
     "student_original_tokenizer_SHA":STUDENTS[student][1],
     "special_policy":"SOURCE_ADDED_CONTROL_TO_RESIDUAL_BY_DEFAULT",
     "static_mapping_summary":dict(counts),
     "synthetic_full_native_mass_checks":numeric,
     "private_map_SHA256":sha(file),
     "source_legacy_ASCII_713_emitted_pieces_qualified":False,
     "real_model_logits_used":False
   }
  print("SOURCE_MAP_BUILT",json.dumps({
      "teacher":source,"rows":width,
      "student_zero_inbound":{s:v["static_mapping_summary"]["student_ordinary_zero_inbound"]
                              for s,v in info[source].items()},
      "residual_ids":{s:v["static_mapping_summary"]["source_special_and_unknown_residual_ids"]
                              for s,v in info[source].items()}},sort_keys=True),flush=True)
 legacy=evaluate_legacy(rows,tok,doc,pair_map)
 for source,student_meta in info.items():
  for student,record in student_meta.items():
   observed=legacy[source][student]
   record["original_ASCII_713_legacy_emitted_source_ordinary_counts"]=observed
   if observed.get("source_emission_unmapped",0)>0:
    raise ValueError("Original qualified 713 ASCII source teacher generated special/unmapped")
   record["source_legacy_ASCII_713_emitted_pieces_qualified"]=True
 report={
  "schema":"tensor64-active-native-teacher-full-output-ASCII16K-static-bridge-v1",
  "source_research_role":"HOST_UNCLEAN_713_TRAIN_ROLE_RESEARCH_ONLY",
  "source_corpus_sha256":LEGACY_PIN,
  "teacher_tokenizers_sha256":{k:v[1] for k,v in NATIVE.items()},
  "student_tokenizers_sha256":{k:v[1] for k,v in STUDENTS.items()},
  "source_training_authorized":False,
  "GPU_used":False,"teacher_full_logits_scored":False,
  "actual_teacher_probability_mass_established":False,
  "all_EOS_added_controls_remain_residual_until_signed_runtime_policy":True,
  "genuine_multi_token_teacher_completion_scored":False,
  "schema_notes":[
   "Map is valid as a static single-source-token longest student-prefix routing only",
   "Native source normalizer may change decoded bytes: compare original contextual source prefixes before KD",
   "Full teacher model output must be normalized with all width classes, not top K",
   "New student tokenizers are UNTRAINED and cannot be substituted for frozen Ultra checkpoint",
   "Source EOS candidates are not equivalent to answer-end absent a verified teacher chat template"
  ],
  "by_teacher":info,
  "elapsed_seconds":time.monotonic()-started,
  "retain_until":"2026-11-30"
 }
 path=opts.out/"ACTIVE_SOURCE_TO_STUDENT_BRIDGE_AGGREGATES_V1.json"
 with path.open("x",encoding="utf8") as f:
  json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
 if json.loads(path.read_text(encoding="utf8"))!=report:
  raise IOError("Aggregate source output changed")
 print("ACTIVE_STATIC_BRIDGES_OK",json.dumps({
  "report_sha256":sha(path),
  "source_native_counts":{k:v[2] for k,v in NATIVE.items()},
  "family_count":len(NATIVE),"student_count":len(STUDENTS),
  "checks":"synthetic native full-head mass; ASCII 713; EOS/PAD residual",
  "duration_seconds":round(report["elapsed_seconds"],2)},sort_keys=True),flush=True)


if __name__=="__main__":
 main()
