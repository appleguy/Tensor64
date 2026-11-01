"""Produce a new, non-overwriting SCO-301 wrapper for re-pinned policy gate."""
from pathlib import Path
import hashlib
import json

ROOT=Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101")
ORIGINAL=ROOT/"SMOKE1343-20261101-01"/"CUDA1343_ADMITTED_SMOKE.py"
TARGET=ROOT/"SMOKE1343-20261101-02"/"CUDA1343_ADMITTED_SMOKE_V2.py"
GATE=ROOT/"gpu-supervisor-v11-gpu1-cofit"/"lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py"
NEW_GATE_SHA="d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"
assert hashlib.sha256(GATE.read_bytes()).hexdigest()==NEW_GATE_SHA
assert not TARGET.exists()
content=ORIGINAL.read_bytes()
def update(old,new):
    global content
    old=old.encode("ascii");new=new.encode("ascii")
    assert content.count(old)==1,(old,content.count(old))
    content=content.replace(old,new)
update('OUTPUT = BASE / "CUDA_DEVICE_SMOKE_RECEIPT.json"',
       'OUTPUT = Path(r"F:\\Tensor64-TeacherEval\\CUDA1343-20261101\\SMOKE1343-20261101-02") / "CUDA_DEVICE_SMOKE_RECEIPT.json"')
update('GATE = Path(r"E:\\Tensor64\\sco301\\lfm25_base_vocab16k_heal_gpu1_policy_v2.py")',
       'GATE = Path(r"F:\\Tensor64-TeacherEval\\CUDA1343-20261101\\gpu-supervisor-v11-gpu1-cofit\\lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py")')
update('EXPECTED_GATE = "eabc464736f35e002a5ff70f4121eb921ba8980cebe798583ae41f305f34d0c5"',
       'EXPECTED_GATE = "'+NEW_GATE_SHA+'"')
TARGET.write_bytes(content)
print(json.dumps({"original_wrapper_sha256":hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
                  "new_wrapper_sha256":hashlib.sha256(content).hexdigest(),
                  "new_gate_sha256":NEW_GATE_SHA,
                  "three_exact_replacements":True},sort_keys=True))
