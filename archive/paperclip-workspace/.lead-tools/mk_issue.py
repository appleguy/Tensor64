import json,sys,subprocess,os
# usage: mk_issue.py spec.json  -> creates issue via API, prints identifier
spec=json.load(open(sys.argv[1]))
base={"projectId":"3fc929dc-4663-41c9-b3b4-a5022901d135","parentId":"515c8800-267a-4767-9b9b-012a7fbaeb6b","status":"todo","priority":"high"}
base.update(spec)
A=os.path.dirname(os.path.abspath(__file__))+"/api.sh"
r=subprocess.run([A,"POST","/api/companies/"+os.environ["PAPERCLIP_COMPANY_ID"]+"/issues",json.dumps(base)],capture_output=True,text=True)
try:
    d=json.loads(r.stdout); print(d.get("identifier"), d.get("status"), d.get("error") or "", d.get("id"))
except Exception: print("ERR", r.stdout[:400])
