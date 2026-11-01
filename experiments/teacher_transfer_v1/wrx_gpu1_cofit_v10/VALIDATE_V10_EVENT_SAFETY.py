"""Synthetic CPU event payload tests + fresh live WRX admission negative proof.

NEVER changes canonical leases, model services, GPU power, driver event logs.
"""
from pathlib import Path
import hashlib,importlib,json,sys
sup=Path(r"E:\Tensor64\sco301\gpu-supervisor-v10-gpu1-cofit")
sys.path.insert(0,str(sup))
import gpu_sequence_supervisor_v10_gpu1_cofit_sco301 as m
r=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\gpu1-admission-v9")
source_spec=Path(r"E:\Tensor64\sco301\C1_POSTTRAINED_LFM_Q4_GPU1_COFIT_SPEC_20261101.json")
spec=json.loads(source_spec.read_text())
cases=[
("clean_24h_window",{"matched":0,"excluded":[],"otherCount":0},True),
("one_approved_disposition",{"matched":1,"excluded":[{"recordId":1284608,"provider":"nvlddmkm","eventId":153,"level":2}],"otherCount":0},True),
("undispositioned_driver_fault",{"matched":1,"excluded":[],"otherCount":1},False),
("unknown_excluded_record",{"matched":1,"excluded":[{"recordId":1292984,"provider":"nvlddmkm","eventId":153,"level":2}],"otherCount":0},False),
("count_mismatch",{"matched":2,"excluded":[],"otherCount":0},False),
("missing_count",{"excluded":[],"otherCount":0},False),
("invalid_source_type",None,False),
]
results=[]
for label,payload,expected in cases:
 try:
  y=m.validate_24h_event_payload(payload)
  passed=True
 except Exception as e:passed=False
 if passed!=expected:raise AssertionError("incorrect event admission semantics: "+label)
 results.append({"name":label,"expected_to_pass":expected,"observed_pass":passed})
try:
 m.Seq(spec).admission()
except Exception as exc:
 live_admitted=False; reason=type(exc).__name__+": "+str(exc)[:270]
else:
 live_admitted=True;reason="UNEXPECTED ADMISSION"
if live_admitted or "unapproved fatal hardware/driver events" not in reason:
 raise AssertionError("actual current undispositioned event did not fail live preflight")
record={
"schema":"tensor64-SCO301-GPU1-v10-event-safety-preflight-v1",
"v10_supervisor_sha256":hashlib.sha256((sup/"gpu_sequence_supervisor_v10_gpu1_cofit_sco301.py").read_bytes()).hexdigest(),
"new_GPU1_policy_sha256":"a3923631af1d06bfb74c9e26f629421451b61c030942949bb55fe0ffe9be9f79",
"test_count":len(results),"synthetic_event_cases":results,
"current_live_admitted":False,"live_rejection":reason,
"original_lease_written":False,"GPU_weights_loaded":False,
"scheduled_Qwen_relaunch_task_modified":False}
out=r/"V10_NEGATIVE_PREFLIGHT_RECEIPT.json"
with out.open("x") as f:json.dump(record,f,indent=2)
assert json.loads(out.read_text())==record
print(json.dumps({"tests":len(results),"synthetic_pass_fail_correct":True,
    "live_admitted":live_admitted,"live_reason":reason,
    "supervisor_sha256":record["v10_supervisor_sha256"],
    "receipt_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}))
