"""Readback validation of tiny synthetic PyTorch SDPA control; no model/GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
P=HERE/"CPU_SDPA_SYNTHETIC_V3_RESULT.json"
EXPECTED="4bb3f87797e64e371d0542b867cc4d02a2b54dc3cb7322370d84c69c10327c8c"
digest=hashlib.sha256(P.read_bytes()).hexdigest()
if digest!=EXPECTED:
    raise ValueError("Verified host result SHA drift")
d=json.loads(P.read_text(encoding="utf8"))
if not (d["source_role"]=="SYNTHETIC_ONLY_NO_MODEL_WEIGHTS_NO_C1" and
        d["GPU_used"] is False and d["device"]=="cpu" and
        d["cases"]==24 and len(d["results"])==24):
    raise ValueError("Invalid synthetic-only role or incomplete samples")
seen=set()
counts=Counter()
for item in d["results"]:
    length=item["full_length"]
    seed=item["seed"]
    if length not in (64,128,256) or seed not in range(8) or (length,seed) in seen:
        raise ValueError("Unexpected/duplicate seed or length")
    seen.add((length,seed))
    counts[length]+=1
    if item["causal_suffix_changed_max_mean"][0]!=0:
        raise ValueError("Future-content dependence in synthetic causal primitive")
    if item["causal_explicit_mask_max_mean"][0]!=0:
        raise ValueError("Causal explicit mask mismatch")
    if item["noncausal_suffix_changed_max_mean"][0]<=.001:
        raise ValueError("Positive control failed")
if counts!={64:8,128:8,256:8}:
    raise ValueError("Incomplete shape groups")
if abs(d["max_target_diff"]["sdpa_full_vs_prefix"]-0.00390625)>1e-12:
    raise ValueError("Prefix versus full statistic drift")
if abs(d["max_target_diff"]["sdpa_vs_fp32_eager_causal"]-0.0078125)>1e-12:
    raise ValueError("FP32 reference statistic drift")
print("SYNTHETIC_SDPA_INDEPENDENT_READBACK_OK",json.dumps({
    "sha256":digest,"cases":24,"by_shape":dict(counts),
    "causal_suffix_content_max_abs":0,
    "causal_full_prefix_max_abs":d["max_target_diff"]["sdpa_full_vs_prefix"],
    "noncausal_future_positive_min_abs":d["max_target_diff"]["noncausal_suffix_positive_control_min"]},sort_keys=True))
