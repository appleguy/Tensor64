"""Stage a disjoint C1 native scorer with only the new approved v11 gate pin."""
from pathlib import Path
import hashlib, json, shutil

B=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
SOURCE=B/"scorer-package"/"src"
R=B/"Q8XL-SCORER-V11-20261101-01"
HEADER="c1_posttrained_admitted_launch_gpu1_policy_v2.hpp"
EXPECTED_HEADER="c4b7f6285547cd452ed823cd298cdf33d6dd544a2dc47dc720b bdda77746e303".replace(" ","")
EXPECTED_CPP="19ee99e34faa60a48310dea5d5f8ccb717a0f1bf2ebc753def46860afc9595d8"
OLD_GATE_SHA="eabc464736f35e002a5ff70f4121eb921ba8980cebe798583ae41f305f34d0c5"
NEW_GATE_SHA="d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"
OLD_GATE=r"E:\Tensor64\sco301\lfm25_base_vocab16k_heal_gpu1_policy_v2.py"
NEW_GATE=r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def swap(data, old, new):
    old=old.encode("ascii");new=new.encode("ascii")
    if data.count(old)!=1:
        raise RuntimeError(f"replacement count mismatch {data.count(old)}: {old!r}")
    return data.replace(old,new)

def main():
    h=(SOURCE/HEADER).read_bytes()
    if sha(h)!=EXPECTED_HEADER:raise ValueError(f"original native header drift: {sha(h)}")
    if sha((SOURCE/"c1_posttrained_cofit_sparse_gpu1_v4.cpp").read_bytes())!=EXPECTED_CPP:
        raise ValueError("native scorer CPP has changed")
    if sha(Path(NEW_GATE).read_bytes())!=NEW_GATE_SHA:
        raise ValueError("v11 in-process Python gate has changed")
    patched=swap(swap(h,OLD_GATE,NEW_GATE),OLD_GATE_SHA,NEW_GATE_SHA)
    if R.exists():raise FileExistsError(R)
    shutil.copytree(SOURCE,R/"src")
    (R/"src"/HEADER).write_bytes(patched)
    (R/"bin").mkdir()
    receipt={"schema":"tensor64-sco301-q8xl-native-inprocess-scorer-v11-v1",
             "original_header_sha256":EXPECTED_HEADER,"new_header_sha256":sha(patched),
             "original_cpp_sha256":EXPECTED_CPP,
             "new_gate_sha256":NEW_GATE_SHA,
             "changes":["exact one path pin to v11 gate","exact one SHA pin to v11 gate"],
             "source_checkout_untouched":True,
             "production_cuda_maya_unmodified":True,
             "target":"SM89 GPU1 reference scoring via native llama.cpp b11716 CUDA12"}
    (R/"PREPARE_RECEIPT.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt,sort_keys=True))

if __name__=="__main__":main()
