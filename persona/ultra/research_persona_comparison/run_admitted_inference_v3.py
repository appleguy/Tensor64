#!/usr/bin/env python3
"""Bounded, opt-in local inference executor for immutable Tensor64 request packs.

DO NOT call without an actually reserved idle inference slot. No model loading,
model killing, orchestration, checkpoint writes, or endpoint discovery. Uses
OpenAI-compatible /v1/chat/completions on authorized loopback only.
"""
import argparse
import datetime
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

class BlockRedirects(urllib.request.HTTPRedirectHandler):
    """An OpenAI-compatible loopback service must not redirect any request."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Redirect denied: local inference may not leave loopback")


def local_open(req, timeout):
    """No proxy environment usage or HTTP redirects for private prompt content."""
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),BlockRedirects())
    return opener.open(req,timeout=timeout)


def validate_request_payload(request):
    """Rehash the complete V3 research request before any completion is sent."""
    if request.get("schema")!="t64-proactive-generation-request-v3":
        raise ValueError("Unexpected request schema")
    if request.get("status")!="PREPARED_NOT_GENERATED":
        raise ValueError("Not a prepared research request")
    stage=request.get("stage")
    if stage not in ("sanity","factorial","compact","multiturn"):
        raise ValueError("Unknown V3 stage")
    if type(request.get("seed")) is not int:
        raise ValueError("Missing integer request seed")
    settings=request.get("settings",{})
    if (settings.get("temperature")!=0.7 or settings.get("top_p")!=0.9 or
        settings.get("max_tokens")!=(24 if stage=="compact" else 48)):
        raise ValueError("Unmatched V3 sampling settings")
    messages=request.get("messages")
    if (not isinstance(messages,list) or len(messages)<2 or
        any(not isinstance(m,dict) for m in messages) or
        messages[0].get("role")!="system" or messages[-1].get("role")!="user" or
        any(m.get("role") not in ("system","user","assistant") or
            not isinstance(m.get("content"),str) for m in messages)):
        raise ValueError("Malformed chat message sequence")
    content={k:v for k,v in request.items() if k!="request_sha256"}
    expected=hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False,
                                    separators=(",",":")).encode("utf-8")).hexdigest()
    if request.get("request_sha256")!=expected:
        raise ValueError("Tampered generation request SHA-256")
    return True


def validate_completion(obj,model_id):
    """Require positive model and assistant-role evidence, not HTTP 200 alone."""
    if not isinstance(obj,dict) or obj.get("model")!=model_id:
        raise ValueError("Completion model identity missing or different")
    choices=obj.get("choices")
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
        raise ValueError("No valid completion choices")
    first=choices[0]
    msg=first.get("message")
    if not isinstance(msg,dict) or msg.get("role")!="assistant":
        raise ValueError("No assistant-role model response")
    content=msg.get("content")
    if not isinstance(content,str) or not content.strip():
        raise ValueError("Empty/nontext model output")
    if first.get("finish_reason") not in ("stop","length"):
        raise ValueError("Missing/unsupported completion finish reason")
    return content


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
    with local_open(req,timeout=5) as rsp:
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
        validate_request_payload(request)
        p={"model":record["model_id"],"messages":request["messages"],"seed":request["seed"],
           "temperature":request["settings"]["temperature"],
           "top_p":request["settings"]["top_p"],
           "max_tokens":request["settings"]["max_tokens"],
           "stream":False}
        http=urllib.request.Request(record["endpoint_url"],
                                    data=json.dumps(p).encode("utf-8"),
                                    headers={"Content-Type":"application/json"},method="POST")
        with local_open(http,timeout=480) as rsp:
            obj=json.loads(rsp.read(8*1024*1024))
        s=validate_completion(obj,record["model_id"])
        choices=obj["choices"]
        # Declaration, not verification: source checkpoint fingerprint must be audited separately.
        yield {
            "request_id":request["id"],"request_sha256":request["request_sha256"],
            "source":"ACTUAL_LOCAL_MODEL_GENERATION",
            "model_id":record["model_id"],
            "checkpoint_sha256":record["checkpoint_sha256"],
            "checkpoint_pin_evidence":"LEASE_ATTESTED_NOT_BYTES_REHASHED",
            "server_seed_honored":"NOT_VERIFIED",
            "sampling_parameters_honored":"NOT_VERIFIED",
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
