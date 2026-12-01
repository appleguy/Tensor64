#!/usr/bin/env python3
"""Validate DeepSeek max Tensor64 review classification; never publish partial reasoning."""
import datetime,hashlib,json,pathlib,re,sys
root=pathlib.Path("/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review")
raw=root/"OPENCODE_SESSION_EXPORT.private.json"
if not raw.is_file():raise SystemExit("No OpenCode export; no review to classify")
data=json.loads(raw.read_text(encoding="utf-8"))
messages=data.get("messages") or []
assert data["info"]["id"]=="ses_tensor64_senior_deepseek_v41_max_20261031_v2"
source=root/"EVIDENCE_PACKET_v1.md"
expect=json.loads((root/"SOURCE_RECEIPT.json").read_text())
if hashlib.sha256(source.read_bytes()).hexdigest()!=expect["source_sha256"]:
    raise SystemExit("Source changed; review not qualified")
answers=[x for x in messages if x.get("type")=="assistant" and x.get("finish")=="stop"]
if len(answers)!=1 or messages[-1].get("type")!="idle":
    raise SystemExit("No uniquely completed final response")
final=answers[0]
texts=[p["text"] for p in final.get("content",[]) if p.get("type")=="text"]
if len(texts)!=1 or len(texts[0])<1000:
    raise SystemExit("Final response missing or too short")
text=texts[0].strip()
for i in range(1,6):
    if not re.search(r"(?m)^#{1,4}\s*"+str(i)+r"[\.\):]\s+",text):
        raise SystemExit("Missing ranked section "+str(i))
classes=("PHYS","HOST","SIM","ANALYTIC","ADVICE")
absent=[x for x in classes if not re.search(r"\b"+x+r"\b",text)]
if absent:raise SystemExit("Missing evidence classification "+repr(absent))
all_tools=[part for message in messages for part in message.get("content",[]) if part.get("type")=="tool"]
if not any(p.get("name")=="read" and
        "EVIDENCE_PACKET_v1.md" in str(p.get("state",{}).get("input",{}).get("path",""))
        and p.get("state",{}).get("status")=="completed" for p in all_tools):
    raise SystemExit("No successful packet read")
for t in all_tools:
    if t.get("name") not in ("read","shell"):
        raise SystemExit("Unexpected tool in read-only review: "+str(t.get("name")))
    if t.get("name")=="shell":
        cmd=str(t.get("state",{}).get("input",{}))
        if "shasum" not in cmd and "sha256sum" not in cmd:
            raise SystemExit("Unapproved shell tool action")
out=root/"DEEPSEEK_MAYA_S_MAX_REVIEW_v1.md"
receipt=root/"DEEPSEEK_MAYA_S_MAX_REVIEW_v1.receipt.json"
if out.exists() or receipt.exists():raise SystemExit("Previous published artifact exists")
preface=("# Independent Tensor64 senior review: DeepSeek V4.1 Maya-S, Max reasoning\n\n"
"**Evidence classification: ADVICE (model-generated reviewer analysis, not independently measured N64 performance).** "
"Within the review: PHYS = physical-console observations reported in the frozen packet; "
"HOST = host tests/artifacts reported in that packet; SIM = simulation; "
"ANALYTIC = mathematical derivation; ADVICE = new judgment or recommendation. "
"Every underlying observation remains subject to its original source's limitations.\n\n"
"Source: SHA-256 "+expect["source_sha256"]+
"; prompt SHA-256 "+expect["prompt_sha256"]+
". No external sources or paid model inference.\n\n---\n\n")
out.write_text(preface+text+"\n")
record={"completed_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "model":"DeepSeek-V4.1-Flash-1017 Maya-S","reasoning_configured":"max numeric budget 100",
    "session_id":data["info"]["id"],"classification":"ADVICE",
    "evidence_labels":classes,"source_sha256":expect["source_sha256"],
    "prompt_sha256":expect["prompt_sha256"],"final_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
    "message_count":len(messages),"final_finish":"stop",
    "tool_calls":[{"name":p.get("name"),"status":p.get("state",{}).get("status")} for p in all_tools],
    "final_tokens":final.get("tokens"),
    "result_verified":"source-and-format-qualified; assertions remain advice"}
receipt.write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps({k:record[k] for k in ("classification","final_sha256","message_count","tool_calls","final_finish")},indent=2))
