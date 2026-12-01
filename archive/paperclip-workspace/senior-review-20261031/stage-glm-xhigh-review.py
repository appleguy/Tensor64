#!/usr/bin/env python3
"""Isolated xhigh OpenCode review, same source and same assignment except requested effort."""
import json,pathlib,hashlib,datetime,difflib
src=pathlib.Path("/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031")
low=src/"glm-maya-l-low-review"
dst=src/"glm-maya-l-xhigh-review"
dst.mkdir(exist_ok=True)
original=(low/"GLM_PROMPT.txt").read_text(encoding="utf-8")
old="reviewer running at low reasoning"
new="reviewer running at xhigh reasoning"
assert original.count(old)==1
high=original.replace(old,new,1)
assert high.replace(new,old,1)==original
manifest=json.loads((src/"SOURCE_MANIFEST_v1.json").read_text())
assert manifest["packetSha256"]==hashlib.sha256((src/"EVIDENCE_PACKET_v1.md").read_bytes()).hexdigest()
link=dst/"EVIDENCE_PACKET_v1.md"
if not link.exists():link.symlink_to(src/"EVIDENCE_PACKET_v1.md")
assert link.resolve()==(src/"EVIDENCE_PACKET_v1.md")
p=dst/"GLM_PROMPT.txt"
if p.exists():assert p.read_text(encoding="utf-8")==high
else:p.write_text(high,encoding="utf-8")
l=dst/"AGENTS.md"
agent=(low/"AGENTS.md").read_text(encoding="utf-8")
agent=agent.replace("low reasoning","xhigh reasoning").replace("low-review", "xhigh-review")
if l.exists():assert l.read_text(encoding="utf-8")==agent
else:l.write_text(agent,encoding="utf-8")
conf_src=pathlib.Path("/Volumes/NVM/Paperclip/backends/opencode-glm-flash/config/opencode/opencode.json")
conf=json.loads(conf_src.read_text(encoding="utf-8"))
model=conf["provider"]["native-fleet"]["models"]["wrx80/glm-5.3-flash-maya-l"]
assert model["limit"]["context"]==98304 and conf["compaction"]=={"auto":True,"keep":{"tokens":12000}}
assert model["options"]["reasoningEffort"]=="low"
model["options"]["reasoningEffort"]="xhigh"
model["variants"]["xhigh"]={"reasoningEffort":"xhigh"}
assert model["variants"]["low"]=={"reasoningEffort":"low"}
conf["model"]="native-fleet/wrx80/glm-5.3-flash-maya-l"
conf["small_model"]=conf["model"]
cp=dst/"config"/"opencode"/"opencode.json"
cp.parent.mkdir(parents=True,exist_ok=True)
cfg=json.dumps(conf,indent=2)+"\n"
if cp.exists():assert cp.read_text()==cfg
else:cp.write_text(cfg)
receipt={"createdUtc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
"model":"native-fleet/wrx80/glm-5.3-flash-maya-l#xhigh",
"checkpoint":"Maya-L","context":98304,"mtp_draft":2,
"argonevidence_sha256":manifest["packetSha256"],
"prompt_low_sha256":hashlib.sha256(original.encode()).hexdigest(),
"prompt_xhigh_sha256":hashlib.sha256(high.encode()).hexdigest(),
"prompt_delta":"only low reasoning → xhigh reasoning; rest byte-identical",
"effective_effort_requested":"xhigh; Maya maps xhigh to max internally",
"isolated_config":str(cp),"global_config_unchanged":True}
r=dst/"SOURCE_RECEIPT.json"
if r.exists():assert json.loads(r.read_text())["prompt_xhigh_sha256"]==receipt["prompt_xhigh_sha256"]
else:r.write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))
