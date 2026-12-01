import json,pathlib,hashlib,datetime
base=pathlib.Path("/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/deepseek-v41-maya-s-max-review")
p=base/"config/opencode/opencode.json"
old=p.read_bytes();cfg=json.loads(old)
assert cfg["model"]=="native-fleet/wrx80/deepseek-v4.1-flash-maya-s"
pr=cfg["provider"]["native-fleet"]
old_key="wrx80/deepseek-v4.1-flash-maya-s"
assert old_key in pr["models"]
for suffix,desc in (("4090","RTX4090 alone with RAM expert copies"),("three","2xRTX4090+RTX3090 layer split")):
    k=old_key+"-"+suffix
    if k in pr["models"]:raise RuntimeError("model exists")
    md=json.loads(json.dumps(pr["models"][old_key]))
    md["name"]="DeepSeek V4.1 Maya-S "+desc
    pr["models"][k]=md
new="native-fleet/"+old_key+"-4090"
cfg["model"]=cfg["small_model"]=new
assert cfg["compaction"]["auto"]==True and cfg["compaction"]["keep"]["tokens"]==12000
bak=p.with_name("opencode.json.before-4090-review-20261031")
if bak.exists():raise RuntimeError("backup exists")
bak.write_bytes(old)
p.write_text(json.dumps(cfg,indent=2)+"\n")
assert json.loads(p.read_text())["model"]==new
rec={"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"model":new,
     "old_model_preserved":True,"context":98304,
     "compaction":cfg["compaction"],"snapshot":"OpenCode messages only, not portable GPU KV",
     "time":datetime.datetime.now(datetime.timezone.utc).isoformat()}
(base/"GPU4090_REVIEW_CONFIG_RECEIPT.json").write_text(json.dumps(rec,indent=2))
print(json.dumps(rec))
