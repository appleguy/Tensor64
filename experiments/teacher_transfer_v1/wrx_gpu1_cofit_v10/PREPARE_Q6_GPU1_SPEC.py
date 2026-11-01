import json,hashlib
from pathlib import Path
ORIGINAL=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q4_GPU1_COFIT_V10_SPEC_20261101.json")
OUT=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q6_GPU1_COFIT_V10_SPEC_20261101.json")
SOURCE_MODEL=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-Q6_K-49c14831\LFM2.5-8B-A1B-Q6_K.gguf")
REV="49c14831707011e64d70b2ebd8462ba08d608434"
SHA="7ccf57a2d410d8822d1560a1ca10c8318f3e15d6a8f6d42d1903d58e80ea20a6"
BASE_SHA="16c7d63727a71a1adbfc07c8fced23612a18f1d320b2c4487688f3305ce57ae0"
PARITY=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\Q6_POSTTRAINED_TOKENIZER_PARITY_001\RECEIPT.json")
def sha(f):
 h=hashlib.sha256()
 with open(f,"rb") as src:
  for b in iter(lambda:src.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()
if OUT.exists():raise FileExistsError("one-shot Q6 spec exists")
if sha(ORIGINAL)!=BASE_SHA or sha(SOURCE_MODEL)!=SHA:raise ValueError("pinned original Q4 spec or official Q6 weights drifted")
p=json.loads(PARITY.read_text())
if p["exact_matches"]!=26 or p["official_Q6_SHA256"]!=SHA:raise ValueError("official Q6 exact C1 tokenizer parity not verified")
original=json.loads(ORIGINAL.read_text())
s=json.loads(json.dumps(original))
oldroot=original["root"]
newroot=r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q6_run_20261101_03"
if Path(newroot).exists():raise FileExistsError("Q6 run output path already exists")
s["root"]=newroot
s["holder"]="SCO-301-LFMPOST-Q6-C1-GPU1-20261101-V10"
s["deadline_utc"]="2026-11-01T22:30:00Z"
s["purpose"]="Matched native post-trained Q6_K full logits, 660 C1 approved-for-scoring rows; one dedicated RTX4090 GPU1, strict native admission and host working set budget, DeepSeek GPU0 unchanged"
s["custom_metadata"]["official_posttrained_LFM_GGUF_sha256"]=SHA
s["custom_metadata"]["native_prefix_parity"]="Official Q6_K GGUF versus posttrained HF tokenizer: 26/26 exact native IDs"
s["custom_metadata"]["native_prefix_parity_receipt_sha256"]=sha(PARITY)
s["custom_metadata"]["source"]="OWNER_AUTHORIZED_Q6_QUANT_PRECISION_COMPARISON_AFTER_Q4_BF16_REFERENCE"
s["custom_metadata"]["Q6_checkpoint_rev"]=REV
s["custom_metadata"]["prior_matched_Q4_full_native_rows"]=660
s["custom_metadata"]["prior_matched_BF16_full_native_rows"]=660
s["custom_metadata"]["GPU1_memory_budget"]="full RTX4090 VRAM, host 10GiB private commit 8GiB working set"
s["jobs"][0]["name"]="posttrained_lfm_q6_C1_660_full_native_logits_GPU1"
s["jobs"][0]["cwd"]=newroot
s["jobs"][0]["argv"][1]=str(SOURCE_MODEL)
s["jobs"][0]["argv"]=[v.replace(oldroot,newroot) for v in s["jobs"][0]["argv"]]
s["jobs"][0]["expect_files"]=[v.replace(oldroot,newroot) for v in s["jobs"][0]["expect_files"]]
if s["gpu_index"]!=1 or s["jobs"][0]["argv"][6]!="2" or s["jobs"][0]["argv"][7]!="99":
 raise ValueError("GPU1 v10 Q6 spec changed safety shape")
with OUT.open("x") as f:json.dump(s,f,indent=2)
if json.loads(OUT.read_text())!=s:raise IOError("Q6 spec readback differs")
print(json.dumps({"spec":str(OUT),"sha256":sha(OUT),"official_Q6":SHA,"GPU_index":s["gpu_index"],"root":newroot,"source_C1_scoring_only":True}))
