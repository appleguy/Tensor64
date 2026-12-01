# Wave 3: dispatch SCO-157's eight candidate HOST investigations (N1..N8) as children of SCO-127.
import json,subprocess,os,re
HERE=os.path.dirname(os.path.abspath(__file__))
def api(m,p,b=None):
    a=[HERE+"/api.sh",m,p]+([json.dumps(b)] if b else [])
    return json.loads(subprocess.run(a,capture_output=True,text=True).stdout)
doc=api("GET","/api/issues/SCO-157/documents/candidate-tasks")["body"]
parts=re.split(r"(?m)^## (?=N\d — )",doc)
secs={}
for p in parts[1:]:
    key=p[:2]; secs[key]="## "+p
    secs[key]=secs[key].split("\n\nAll eight must leave")[0].rstrip()
SRC="0e203cd5-d2fc-47c3-b162-0fc73d557513"; CW="48dd89eb-e5d3-49f3-a290-7a268841d97f"; RT="a4222e05"
agents=api("GET","/api/companies/"+os.environ["PAPERCLIP_COMPANY_ID"]+"/agents")
agents=agents if isinstance(agents,list) else agents.get("agents",[])
RT=[a["id"] for a in agents if a["id"].startswith("a4222e05")][0]
def ov(m,e): return {"adapterConfig":{"model":m,"modelReasoningEffort":e}}
plan={"N1":(RT,ov("gpt-6.1-sol","xhigh"),"high"),"N2":(RT,ov("gpt-6.1-sol","xhigh"),"high"),
"N3":(RT,ov("gpt-6-astra","xhigh"),"medium"),"N4":(CW,ov("gpt-6.1-sol","xhigh"),"high"),
"N5":(SRC,ov("gpt-6-astra","xhigh"),"medium"),"N6":(CW,ov("gpt-6-luna","xhigh"),"high"),
"N7":(RT,ov("gpt-6-astra","xhigh"),"medium"),"N8":(CW,ov("gpt-6-luna","xhigh"),"medium")}
FOOT=open(HERE+"/common_footer.txt").read()
for k,(ag,o,pr) in plan.items():
    s=secs[k]; title=s.split("\n")[0][3:].strip()
    desc="**Source:** SCO-157 `candidate-tasks` document, "+k+" (Lead-dispatched 2026-10-29 ~09:30Z under SCO-127). The full audit is the SCO-157 `report`. HOST work only; no console, SC64 lock, upload, GPU or training in this task.\n\n"+s+"\n\n"+FOOT
    spec={"title":title[:200],"description":desc,"assigneeAgentId":ag,"assigneeAdapterOverrides":o,"priority":pr}
    json.dump(spec,open(f"/tmp/task_{k}.json","w"))
    r=subprocess.run(["python3",HERE+"/mk_issue.py",f"/tmp/task_{k}.json"],capture_output=True,text=True)
    print(k,r.stdout.strip(),r.stderr.strip()[:200])
