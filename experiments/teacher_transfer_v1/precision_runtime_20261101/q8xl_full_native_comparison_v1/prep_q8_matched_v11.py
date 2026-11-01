"""Make an identical scorer/hardware-policy Q8_0 control for the Unsloth Q8XL run."""
from pathlib import Path
import copy,hashlib,json
BASE=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
OLD=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_UNSLOTH_Q8XL_GPU1_V11_SPEC_20261101.json")
NEW=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q8_MATCHED_GPU1_V11_SPEC_20261101.json")
ROOT=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_matched_v11_20261101_06")
MODEL=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-Q8_0-49c14831\LFM2.5-8B-A1B-Q8_0.gguf")
MODEL_SHA="33ab3b8ce6a964fb8ebac89360c9b3cf72c4fa418d5e4c0a94d46883124d5c02"
SCORE_SHA="93e1f52f334ef3699d7394cfe35cb2b31c15b66ec82d1bdd6ece6017c7292d99"
SUP_SHA="616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec"
PARITY=BASE/"Q8_POSTTRAINED_TOKENIZER_PARITY_001"/"RECEIPT.json"
ROOT_OLD=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05")

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()

def main():
 if NEW.exists() or ROOT.exists():raise FileExistsError("one-shot Q8 control already exists")
 old=json.loads(OLD.read_text())
 if old["gpu_index"]!=1 or old["gpu_uuid"]!="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9":
  raise ValueError("source original Q8XL GPU1 proof missing")
 if old["jobs"][0]["argv"][3]!="reference" or old["jobs"][0]["argv"][6:9]!=["2","99","none"]:
  raise ValueError("control would have different GPU workload shape")
 if sha(Path(old["jobs"][0]["argv"][0]))!=SCORE_SHA:
  raise ValueError("native in-process scorer executable changed")
 if sha(MODEL)!=MODEL_SHA:raise ValueError("official LiquidAI published Q8_0 hash changed")
 p=json.loads(PARITY.read_text())
 if p.get("exact_matches")!=26 or p.get("official_Q8_SHA256")!=MODEL_SHA:
  raise ValueError("official Q8_0 native ID parity not exact")
 s=copy.deepcopy(old)
 s["root"]=str(ROOT)
 s["holder"]="SCO-301-LFMPOST-Q8-MATCHED-C1-GPU1-20261101-V11-01"
 s["deadline_utc"]="2026-11-01T23:15:00Z"
 s["purpose"]="Matched Q8_0 CUDA12-native C1 full 660x128K control, same 450W policy and in-process SCO-301 v11 gate as Unsloth Q8XL, reference scoring only"
 a=s["jobs"][0]
 a["name"]="posttrained_lfm_q8_matched_v11_C1_660_GPU1"
 a["argv"][1]=str(MODEL)
 a["argv"][4]=str(ROOT/"T64LP001_LFM_POST_Q8_MATCHED_C1_660_F32LE.bin")
 a["argv"][5]=str(ROOT/"GOLD_NLL_NATIVE_LFM_POST_Q8_MATCHED_660.jsonl")
 a["expect_files"]=[a["argv"][4],a["argv"][5]]
 a["cwd"]=str(ROOT)
 s["custom_metadata"]={
  "schema":"tensor64-C1-native-v11-matched-throughput-Q8-0-control-v1",
  "model_repo":"LiquidAI/LFM2.5-8B-A1B-GGUF","source_model":"LiquidAI/LFM2.5-8B-A1B posttrained",
  "model_revision":"49c14831707011e64d70b2ebd8462ba08d608434",
  "model_sha256":MODEL_SHA,"precision":"Q8_0, no below-Q8 inference",
  "model_source_parity":"26/26 official posttrained HF native token IDs",
  "native_scorer_SHA256":SCORE_SHA,"same_C1_requests":old["jobs"][0]["argv"][2],
  "previous_Q8XL_spec_SHA256":sha(OLD),
  "policy_sha256":"ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105",
  "same_GPU1_supervisor_SHA256":SUP_SHA,
  "source_role":"C1 scoring only; no student training", "no_new_paid_services":True,
  "no_GPU0_disruption":True,"no_model_quantization":True
 }
 if s["jobs"][0]["argv"][6:9]!=["2","99","none"] or len(s["jobs"])!=1 or a["kind"]!="gpu":
  raise ValueError("native C1 GPU control changed safety shape")
 NEW.write_text(json.dumps(s,sort_keys=True,indent=2)+"\n")
 if json.loads(NEW.read_text())!=s:raise IOError("spec readback")
 print(json.dumps({"spec":str(NEW),"spec_sha256":sha(NEW),"official_Q8_model_SHA256":MODEL_SHA,
                    "matched_gpu1_scoring_only":True}))
if __name__=="__main__":main()
