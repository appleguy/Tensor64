"""Re-pin the exact WRX GPU policy to an isolated v11 SCO-301 supervisor.
Never edits source supervisor, source admission gate, or live policy.
Every mutation is a single exact-byte replacement verified against original SHA.
"""
import hashlib
import json
from pathlib import Path

SRC_SUPERVISOR = Path(r"E:\Tensor64\sco301\gpu-supervisor-v10-gpu1-cofit")
SRC_GATE = Path(r"E:\Tensor64\sco301\lfm25_base_vocab16k_heal_gpu1_policy_v2.py")
POLICY = Path(r"E:\z-home\z-agent\ops\wrx80\gpu_policy.json")
ROOT = Path(r"F:\Tensor64-TeacherEval\CUDA1343-20261101\gpu-supervisor-v11-gpu1-cofit")
OLD_POLICY_SHA = "a3923631af1d06bfb74c9e26f629421451b61c030942949bb55fe0ffe9be9f79"
NEW_POLICY_SHA = "ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
OLD_SUP_SHA = "48dc69f4cd7bd2016725a5934eb67c8d07d01041d63c9d16fb767ace53341fb5"
OLD_PRODUCER_SHA = "753d280d4c90c5d08c5385e03d52f0d665c24791e0279d5b0cefc595ffe10b2f"
OLD_GATE_SHA = "eabc464736f35e002a5ff70f4121eb921ba8980cebe798583ae41f305f34d0c5"

def digest(buf):
    return hashlib.sha256(buf).hexdigest()

def source(path, expected):
    data=path.read_bytes()
    if digest(data)!=expected: raise RuntimeError("original changed: "+str(path))
    return data

def replace_one(data, old, new):
    old=old.encode("ascii"); new=new.encode("ascii")
    if data.count(old)!=1: raise RuntimeError("unsafe replacement count "+str(data.count(old)))
    changed=data.replace(old,new)
    if changed.count(new)!=1: raise RuntimeError("modified pin not unique")
    return changed

def main():
    if digest(POLICY.read_bytes())!=NEW_POLICY_SHA:
        raise RuntimeError("live GPU policy changed again; do not create supervisor")
    producer_name="wrx_admitted_receipt_sco301_gpu1_cofit_v2.py"
    supervisor_name="gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py"
    gate_name="lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py"
    original_producer=source(SRC_SUPERVISOR / producer_name, OLD_PRODUCER_SHA)
    original_supervisor=source(SRC_SUPERVISOR / "gpu_sequence_supervisor_v10_gpu1_cofit_sco301.py", OLD_SUP_SHA)
    original_gate=source(SRC_GATE, OLD_GATE_SHA)
    repinned_producer=replace_one(original_producer,
                                  'POLICY_SHA256 = "'+OLD_POLICY_SHA+'"',
                                  'POLICY_SHA256 = "'+NEW_POLICY_SHA+'"')
    new_producer_sha=digest(repinned_producer)
    repinned_supervisor=replace_one(original_supervisor,
                                   "RECEIPT_PRODUCER_SHA256 = '"+OLD_PRODUCER_SHA+"'",
                                   "RECEIPT_PRODUCER_SHA256 = '"+new_producer_sha+"'")
    repinned_gate=replace_one(original_gate,
                              'WRX_POLICY_SHA256 = "'+OLD_POLICY_SHA+'"',
                              'WRX_POLICY_SHA256 = "'+NEW_POLICY_SHA+'"')
    ROOT.mkdir(parents=True,exist_ok=False)
    for name,data in ((producer_name,repinned_producer),
                      (supervisor_name,repinned_supervisor),
                      (gate_name,repinned_gate)):
        (ROOT / name).write_bytes(data)
        if (ROOT/name).read_bytes()!=data: raise IOError("readback mismatch")
    record=dict(schema="tensor64-sco301-policy-repin-v11-exact-one-line-v1",
                original_supervisor_sha256=OLD_SUP_SHA,
                original_producer_sha256=OLD_PRODUCER_SHA,
                original_gate_sha256=OLD_GATE_SHA,
                previous_policy_sha256=OLD_POLICY_SHA,
                live_policy_sha256=NEW_POLICY_SHA,
                new_supervisor_sha256=digest(repinned_supervisor),
                new_producer_sha256=new_producer_sha,
                new_gate_sha256=digest(repinned_gate),
                changes=["producer: one expected policy SHA pin",
                         "supervisor: one expected producer SHA pin",
                         "gate: one expected policy SHA pin"],
                originals_preserved=True,actual_live_policy_unmodified=True)
    (ROOT/"REPIN_RECEIPT.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(record,sort_keys=True))
if __name__=="__main__": main()
