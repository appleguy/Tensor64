"""Create once: official posttrained Unsloth Q8_K_XL native C1 score spec, GPU1."""
import copy,hashlib,json
from pathlib import Path
BASE=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
ORIG=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q8_GPU1_COFIT_V10_SPEC_20261101.json")
OUT=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_UNSLOTH_Q8XL_GPU1_V11_SPEC_20261101.json")
ROOT=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05")
MODEL=Path(r"F:\Tensor64-TeacherModels\LFM25-8B-A1B-POST-Unsloth-Q8_K_XL-37563684\LFM2.5-8B-A1B-UD-Q8_K_XL.gguf")
EXPECTED_MODEL="3e3df81ea436475a727905f01968069f0d2b4bc361b831f10d9137b004c3c395"
PARITY=BASE/"COMMUNITY_Q8_XL_POSTTRAINED_PARITY_001"/"RECEIPT.json"
PARITY_SHA="02cbe5c2a7fb7c0812ee669d232f3697ab1a58b7334fe2ae3ff465aa3f9c0f5b"
REQ=BASE/"C1-native-score-inputs"/"requests.bin"
REQ_SHA="ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9"
SCORER=BASE/"Q8XL-SCORER-V11-20261101-01"/"bin"/"c1_posttrained_cofit_sparse_gpu1_v11.exe"
SCORER_SHA="93e1f52f334ef3699d7394cfe35cb2b31c15b66ec82d1bdd6ece6017c7292d99"
SUPERVISOR=Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py")
SUP_SHA="616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec"
POLICY_SHA="ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
GPU1="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9"
FULL=ROOT/"T64LP001_LFM_POST_Q8XL_C1_FULL_660_F32LE.bin"
NLL=ROOT/"GOLD_NLL_NATIVE_LFM_POST_Q8XL_660.jsonl"

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if OUT.exists() or ROOT.exists():raise FileExistsError("one-shot output/spec already exists")
    for path,want in ((SCORER,SCORER_SHA),(SUPERVISOR,SUP_SHA),(PARITY,PARITY_SHA),(REQ,REQ_SHA)):
        if sha(path)!=want:raise RuntimeError("source hash drift: "+str(path))
    if MODEL.stat().st_size!=9340497504:raise RuntimeError("Q8XL size mismatch")
    model_source=json.loads((MODEL.parent/"SOURCE_RECEIPT.json").read_text())
    if model_source.get("SHA256")!=EXPECTED_MODEL or model_source.get("model_repo")!="unsloth/LFM2.5-8B-A1B-GGUF":
        raise RuntimeError("professionally published Q8XL provenance mismatch")
    parity=json.loads(PARITY.read_text())
    if parity.get("exact_matches")!=26 or parity.get("community_Q8_XL_SHA256")!=EXPECTED_MODEL or parity.get("mismatches"):
        raise RuntimeError("official posttrained native C1 tokenizer parity not exact")
    previous=json.loads(ORIG.read_text())
    if previous["gpu_index"]!=1 or previous["gpu_uuid"]!=GPU1 or len(previous["jobs"])!=1:
        raise ValueError("Q8 baseline GPU1 spec shape changed")
    s=copy.deepcopy(previous)
    s["root"]=str(ROOT)
    s["holder"]="SCO-301-LFMPOST-UNSLOTH-Q8XL-C1-GPU1-20261101-V11-01"
    s["deadline_utc"]="2026-11-01T23:15:00Z"
    s["purpose"]="Posttrained Unsloth Q8_K_XL native full 660x128K C1 scoring only with new v11 exact policy admission, GPU1 exclusively, no Q4 and no training"
    a=s["jobs"][0]
    a["name"]="posttrained_lfm_q8xl_C1_660_full_native_logits_GPU1"
    a["argv"]=[str(SCORER),str(MODEL),str(REQ),"reference",str(FULL),str(NLL),"2","99","none"]
    a["expect_files"]=[str(FULL),str(NLL)]
    a["cwd"]=str(ROOT)
    if a["kind"]!="gpu" or s.get("event_record_exclusions")!=[1284608,1284691,1284957]:
        raise RuntimeError("safety shape altered")
    s["custom_metadata"]={
        "schema":"tensor64-c1-official-posttrained-unsloth-Q8_K_XL-GPU1-score-only-v1",
        "published_author":"Unsloth", "model_repo":model_source["model_repo"],
        "model_revision":model_source["revision"],
        "model_SHA256":EXPECTED_MODEL,"model_size_bytes":MODEL.stat().st_size,
        "model_precision":"UD-Q8_K_XL; no lower-bit teacher inference",
        "native_posttrained_tokenizer_parity":"26/26 official posttrained HF IDs",
        "native_parity_receipt_sha256":PARITY_SHA,
        "request_binary_sha256":REQ_SHA,"C1_source_role":"teacher scoring only; no student training",
        "native_scorer_executable_sha256":SCORER_SHA,
        "versioned_v11_supervisor_sha256":SUP_SHA,
        "current_policy_sha256_at_spec_creation":POLICY_SHA,
        "CPU_threads_max":2,"host_private_commit_max_GiB":10,"host_physical_workingset_max_GiB":8,
        "GPU0_DeepSeek_unmodified":True,"GPU1_exclusive":True,"GPU2_unmodified":True,
        "no_model_reload_Qwen":True,"no_new_paid_services":True,
        "no_source_disjointness_certification":True
    }
    if a["argv"][6:9]!=["2","99","none"]:raise RuntimeError("resource limits drifted")
    if s["jobs"][0]["argv"][3]!="reference":raise RuntimeError("must produce real full native reference logprobs")
    OUT.write_text(json.dumps(s,sort_keys=True,indent=2)+"\n",encoding="utf8")
    if json.loads(OUT.read_text())!=s:raise IOError("spec readback")
    print(json.dumps({"spec":str(OUT),"spec_sha256":sha(OUT),"holder":s["holder"],"model_sha256":EXPECTED_MODEL,
                      "source_roles":"C1 teacher scoring only","output_root":str(ROOT)}))
if __name__=="__main__":main()
