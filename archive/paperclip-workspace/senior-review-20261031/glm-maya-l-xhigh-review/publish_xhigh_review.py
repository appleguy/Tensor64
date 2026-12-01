import json,pathlib,hashlib,datetime
p=pathlib.Path("/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/glm-maya-l-xhigh-review")
j=json.loads((p/"XHIGH_SESSION_CHECK.private.json").read_text())
assert j["info"]["id"]=="ses_tensor64_senior_glm_xhigh_20261031_v1"
parts=j["messages"]
assert len(parts)==6 and parts[2].get("finish")=="length"
assert parts[4].get("finish")=="stop" and parts[5].get("type")=="idle"
assert not [x for x in parts[2]["content"] if x["type"]=="text"],"would require reviewing partial text separately"
answer=[x["text"] for x in parts[4]["content"] if x.get("type")=="text"]
assert len(answer)==1 and all(f"## {i}." in answer[0] for i in range(1,6))
assert all(k in answer[0] for k in ("PHYS","HOST","SIM","ANALYTIC","ADVICE"))
src=p/"EVIDENCE_PACKET_v1.md";source_sha=hashlib.sha256(src.read_bytes()).hexdigest()
assert source_sha=="4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6"
prompt_receipt=json.loads((p/"SOURCE_RECEIPT.json").read_text())
tool_parts=[x for msg in parts for x in msg.get("content",[]) if x.get("type")=="tool"]
assert len(tool_parts)==2
assert all(x.get("state",{}).get("status")=="completed" for x in tool_parts)
assert all(x.get("name") in ("read","shell") for x in tool_parts)
final_path=p/"GLM_MAYA_L_XHIGH_REVIEW_v1.md"
if final_path.exists():raise RuntimeError("Never overwrite existing delivered review")
final_path.write_text(answer[0].strip()+"\n",encoding="utf-8")
receipt={"source_sha256":source_sha,"source_bytes":len(src.read_bytes()),
         "prompt_sha256":prompt_receipt.get("prompt_glm_sha") or prompt_receipt.get("prompt_sha256"),
         "model":"native-fleet/wrx80/glm-5.3-flash-maya-l",
         "requested_reasoning":"xhigh","actual_variant":parts[4].get("model",{}).get("variant","default"),
         "session_id":j["info"]["id"],"status":"completed","final_finish":"stop",
         "prior_segment_finish":"length","prior_segment_reasoning_only":True,
         "final_tokens_output":parts[4]["tokens"]["output"],
         "final_tokens_cache_read":parts[4]["tokens"]["cache"]["read"],
         "final_sha256":hashlib.sha256(final_path.read_bytes()).hexdigest(),
         "final_bytes":final_path.stat().st_size,
         "tools":[{"name":x["name"],"state":x.get("state",{}).get("status")} for x in tool_parts],
         "source_type":"read-only frozen Tensor64 evidence packet; model output advisory",
         "created_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
(p/"GLM_MAYA_L_XHIGH_REVIEW_v1.receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))
