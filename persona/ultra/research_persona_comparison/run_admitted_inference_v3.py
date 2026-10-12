#!/usr/bin/env python3
"""Bounded, opt-in local inference executor for immutable Tensor64 request packs.

DO NOT call without an actually reserved idle inference slot. No model loading,
model killing, orchestration, checkpoint writes, or endpoint discovery. Uses
OpenAI-compatible /v1/chat/completions on authorized loopback only.
"""
import argparse
import datetime
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def admit(record,when=None):
    now=when or datetime.datetime.now(datetime.timezone.utc)
    if record.get("status")!="EXPLICIT_IDLE_LEASE_GRANTED":
        raise ValueError("No explicit idle-slot lease; generation prohibited.")
    required=("lease_owner","machine","model_id","checkpoint_sha256","lease_expires_utc",
              "workloads_checked_utc","endpoint_url","max_requests","preserve_existing_agents")
    if any(not record.get(x) for x in required):
        raise ValueError("Incomplete lease attestation")
    if record["preserve_existing_agents"] is not True:
        raise ValueError("Noninterference not affirmed")
    expires=datetime.datetime.fromisoformat(record["lease_expires_utc"].replace("Z","+00:00"))
    checked=datetime.datetime.fromisoformat(record["workloads_checked_utc"].replace("Z","+00:00"))
    if expires.tzinfo is None or checked.tzinfo is None:
        raise ValueError("Lease times require timezone")
    if expires<=now or checked>now or (now-checked).total_seconds()>600:
        raise ValueError("Lease expired or workload snapshot stale (>10m)")
    if not isinstance(record["max_requests"],int) or not (1<=record["max_requests"]<=72):
        raise ValueError("Lease cap outside bounded pilot range")
    url=urllib.parse.urlparse(record["endpoint_url"])
    if (url.scheme!="http" or url.hostname!="127.0.0.1" or
        url.path!="/v1/chat/completions" or url.params or url.query or url.fragment or
        url.username or url.password or not url.port):
        raise ValueError("Only literal loopback OpenAI chat endpoints are allowed")
    if record.get("checkpoint_sha256") and len(record["checkpoint_sha256"])!=64:
        raise ValueError("Invalid checkpoint fingerprint")
    return True

def models_endpoint(chat_url):
    parsed=urllib.parse.urlparse(chat_url)
    return f"http://127.0.0.1:{parsed.port}/v1/models"

def preflight(record):
    req=urllib.request.Request(models_endpoint(record["endpoint_url"]),headers={"Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=5) as rsp:
        models=json.loads(rsp.read(1024*1024))
    ids={m.get("id") for m in models.get("data",[]) if isinstance(m,dict)}
    if record["model_id"] not in ids:
        raise ValueError("Pinned model identifier not found; no request sent")
    return sorted(ids)

def generate(record,requests,limit):
    if len(requests)<1:raise ValueError("Empty request pack")
    if limit<1 or limit>record["max_requests"]:raise ValueError("Request count exceeds lease")
    for request in requests[:limit]:
        admit(record)
        if request["status"]!="PREPARED_NOT_GENERATED":
            raise ValueError("Not a prepared research request")
        p={"model":record["model_id"],"messages":request["messages"],"seed":request["seed"],
           "temperature":request["settings"]["temperature"],
           "top_p":request["settings"]["top_p"],
           "max_tokens":request["settings"]["max_tokens"],
           "stream":False}
        http=urllib.request.Request(record["endpoint_url"],
                                    data=json.dumps(p).encode("utf-8"),
                                    headers={"Content-Type":"application/json"},method="POST")
        with urllib.request.urlopen(http,timeout=480) as rsp:
            obj=json.loads(rsp.read(8*1024*1024))
        if obj.get("model") and obj["model"]!=record["model_id"]:
            raise ValueError("Server returned a different model than the pinned identity")
        choices=obj.get("choices") or []
        if not choices or not isinstance(choices[0].get("message",{}).get("content"),str):
            raise ValueError("Unexpected response; no model output recorded")
        s=choices[0]["message"]["content"]
        if not s.strip():raise ValueError("Empty generation")
        # Declaration, not verification: source checkpoint fingerprint must be audited separately.
        yield {
            "request_id":request["id"],"request_sha256":request["request_sha256"],
            "source":"ACTUAL_LOCAL_MODEL_GENERATION",
            "model_id":record["model_id"],
            "checkpoint_sha256":record["checkpoint_sha256"],
            "checkpoint_pin_evidence":"LEASE_ATTESTED_NOT_BYTES_REHASHED",
            "inference_lease_owner":record["lease_owner"],
            "response_text":s,"response_id":obj.get("id"),
            "response_model":obj.get("model"),
            "finish_reason":choices[0].get("finish_reason"),
            "usage":obj.get("usage"),
            "recorded_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "quality_and_preference_status":"NOT_SCORED"
        }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--requests",type=Path,required=True)
    ap.add_argument("--lease",type=Path,required=True)
    ap.add_argument("--out-raw",type=Path,required=True)
    ap.add_argument("--max-requests",type=int,default=1)
    ap.add_argument("--preflight-only",action="store_true")
    args=ap.parse_args()
    record=json.loads(args.lease.read_text(encoding="utf-8"))
    admit(record)
    jobs=load_jsonl(args.requests)
    if args.max_requests>record["max_requests"]:raise ValueError("Above lease maximum")
    identities=preflight(record)
    if args.preflight_only:
        print(json.dumps({"status":"MODEL_ID_ONLY_PREFLIGHT_NO_GENERATION","models":identities}))
        return
    if args.out_raw.exists():raise FileExistsError(args.out_raw)
    args.out_raw.parent.mkdir(parents=True,exist_ok=True)
    # Fresh exclusive file: no accidental overwrite of results or other research jobs.
    fd=os.open(str(args.out_raw),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as out:
            for r in generate(record,jobs,args.max_requests):
                out.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+chr(10))
                out.flush();os.fsync(out.fileno())
    except Exception:
        # Keep any successful append-only observations for inspection; never retry automatically.
        raise
    print(json.dumps({"status":"LOCAL_MODEL_GENERATION_UNSCORED",
                      "completed":args.max_requests,"output":str(args.out_raw)}))

if __name__=="__main__":
    main()
