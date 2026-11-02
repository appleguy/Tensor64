"""Test exact ICLR26 subset-BPE structural gate and token boundary invariants.

CPU-only, source-pinned public official teacher tokenizers and two untrained
16K student candidates. No real model inference, private corpus or GPUs.
"""
import json,hashlib,random,unicodedata
from pathlib import Path
from tokenizers import Tokenizer
from EXISTING_ICLR26_SUBSET_GATE import bpe_structural_gate
R=Path(r"F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101")
PINS=json.loads((R/"TOKENIZERS_AND_TEMPLATES_V1"/"OFFICIAL_TOKENIZER_SOURCES_V1.json").read_text())
ROOT=R/"CUSTOM_16K_TOKENIZERS_V1"
OUT=ROOT/"EXISTING_ICLR26_STRUCTURAL_AND_BOUNDARY_V1.json"
SOURCE_EXPECT="5ebc0d60eb36ebe71badffd7142b5ac5bdb5a99e9c4ed4ebabe38a19f3d747dc"
EXPECTED_CANDIDATE={
  "Groot":"91df451838cce424d6f0658741865e5295a85a49f0884fe57c52857a572e4ed0",
  "Nemotron":"0cddf3256a707375640c1947f29080f94127514af6dcb177c4ebd54c4a187f1f",
}
WORDS=["hello","world","teacher","student","tensor","inference","moon","phase","memory","bit","byte","apple","Groot","Nemotron","text","value","decode","GPU","prefix","merge","token"]
PUNCT=[" ","!","??",";","  ","\n","\t","-","/",": ",". "]
EMOJI=["☕","🎮","—","π","漢字","é","ü","¡","🍏"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def endpoints(tok,s):
 enc=tok.encode(s,add_special_tokens=False)
 return {b for a,b in enc.offsets if b>a and b<=len(s)}, len(enc.ids)
def deterministic_texts():
 rng=random.Random(20261101)
 texts=[]
 for k in range(200):
  tokens=[]
  for _ in range(10):
   word=rng.choice(WORDS)
   if rng.randrange(4)==0:word=word.upper()
   tokens.append(word+rng.choice(PUNCT))
  if k%3==0:tokens.append(rng.choice(EMOJI))
  if k%7==0:tokens.append(' "score": '+str(k*k%997))
  texts.append("".join(tokens))
 return texts
def main():
 if OUT.exists():raise FileExistsError("already checked")
 if sha(ROOT/"EXISTING_ICLR26_SUBSET_GATE.py")!=SOURCE_EXPECT:
  raise ValueError("actual existing ICLR26 structural gate source drift")
 results={}
 samples=deterministic_texts()
 for label,key in (("Groot","Groot_BF16"),("Nemotron","Nemotron_3_5_BF16")):
  src=Path(PINS["roots"][key]["dir"])/"tokenizer.json"
  tgt=ROOT/(label.upper()+"_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json")
  if sha(tgt)!=EXPECTED_CANDIDATE[label]:raise ValueError("candidate input changed")
  source=json.loads(src.read_text(encoding="utf8"))
  target=json.loads(tgt.read_text(encoding="utf8"))
  gate=bpe_structural_gate(source,target)
  source_tok=Tokenizer.from_file(str(src))
  target_tok=Tokenizer.from_file(str(tgt))
  count=0
  src_b=0
  tgt_b=0
  common=0
  mismatch=[]
  roundtrip=0
  for idx,s in enumerate(samples):
   ts,nt=endpoints(source_tok,s)
   cs,nc=endpoints(target_tok,s)
   absent=ts-cs
   if absent and len(mismatch)<6:
    mismatch.append({"test_index":idx,"teacher_endpoints_missing_count":len(absent)})
   count+=1;src_b+=nt;tgt_b+=nc;common+=len(ts&cs)
   if target_tok.decode(target_tok.encode(s,add_special_tokens=False).ids)==s:
    roundtrip+=1
  result={
   "candidate_sha256":sha(tgt),"teacher_source_sha256":sha(src),
   "gate":{k:v for k,v in gate.items() if k not in ("first_source_merges","first_target_merges")},
   "public_deterministic_synthetic_texts":count,
   "source_token_count":src_b,"candidate_token_count":tgt_b,
   "source_endpoints_covered_by_candidate_share":common/sum(
    len(endpoints(source_tok,s)[0]) for s in samples),
   "synthetic_texts_with_any_teacher_boundary_missing":len(mismatch),
   "first_boundary_mismatch_indices":mismatch,
   "target_roundtrip_exact":roundtrip,
   "special_contract_requires_explicit_mapping":True,
   "not_a_trained_student":True,
   "no_private_text":True
  }
  if label=="Groot" and not gate["target_merges_exact_source_prefix"]:
   raise ValueError("Groot exact merge-prefix property disproven")
  if label=="Nemotron" and gate["target_merges_exact_source_prefix"]:
   raise ValueError("Unexpected Nemotron exact prefix; revisit candidate")
  results[label]=result
  print("PUBLIC_MERGE_PREFIX_GATE",json.dumps({
   "model":label,
   "exact_prefix":gate["target_merges_exact_source_prefix"],
   "common_first_merge_count":gate["last_target_merge_source_rank"],
   "text_subset":gate["reduced_token_strings_are_original_subset"],
   "same_pretokenizer":gate["pretokenizers_identical"],
   "same_normalizer":gate["normalizers_identical"],
   "same_specials":gate["native_added_token_texts_equal"],
   "candidate_token_count":tgt_b,"teacher_token_count":src_b,
   "teacher_boundaries_covered_share":result["source_endpoints_covered_by_candidate_share"],
   "roundtrip":roundtrip,
   "first_mismatches":mismatch},sort_keys=True),flush=True)
 report={"schema":"t64-ICLR2026-structural-gate-custom-GrootNemotron16k-v1",
  "models":results,"existing_gate_source_sha256":SOURCE_EXPECT,
  "synthetic_seed":20261101,"GPU_used":False,"no_model_or_inference_used":True,
  "not_math_exact_without_special_semantics_and_canonical_teacher_sequence_tests":True}
 OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf8")
 print("ICLR26_GATE_RECEIPT_SHA256",sha(OUT),flush=True)
if __name__=="__main__":main()
