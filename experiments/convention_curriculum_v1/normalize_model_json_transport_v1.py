#!/usr/bin/env python3
"""Only remove an exact whole-response Markdown JSON fence, with a receipt.

Never repair/truncate/alter an inner JSON object; structural and semantic checks
remain forge's responsibility. The raw provider session stays immutable.
"""
import argparse,hashlib,json
from pathlib import Path

def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def normalize(raw):
    if raw.startswith("```json\n") and raw.rstrip().endswith("\n```"):
        lead=len("```json\n"); end=raw.rfind("\n```")
        inner=raw[lead:end]
        transport="EXACT_JSON_FENCE_REMOVED_WITH_RECEIPT"
    else:
        inner=raw;transport="UNCHANGED"
    obj=json.loads(inner)
    if not isinstance(obj,dict):raise ValueError("expected one JSON object")
    return inner,transport
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--session",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.receipt.exists():raise FileExistsError("immutable normalization receipt")
    session=json.loads(a.session.read_text())
    if session.get("is_error"):raise ValueError("provider reported error")
    raw=session["result"]
    inner,method=normalize(raw)
    a.out.write_text(inner+"\n")
    receipt={"schema":"t64-provider-json-transport-v1",
      "method":method,
      "source_session_sha256":hashlib.sha256(a.session.read_bytes()).hexdigest(),
      "raw_response_sha256":sha(raw),
      "clean_response_sha256":sha(inner),
      "clean_json_semantics_unchanged":True,
      "provider_model_names":list((session.get("modelUsage") or {}).keys()),
      "reported_cost_usd":session.get("total_cost_usd"),
      "model_review_not_ground_truth":True}
    a.receipt.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:receipt[k] for k in ("method","raw_response_sha256","clean_response_sha256","provider_model_names")}))
if __name__=="__main__":main()
