import subprocess,json,time,selectors,datetime,pathlib,hashlib,os
p=subprocess.Popen(['codex','app-server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
s=selectors.DefaultSelector();s.register(p.stdout,selectors.EVENT_READ)
def send(v):p.stdin.write(json.dumps(v)+'\n');p.stdin.flush()
def req(id,method,params=None):
 send({'id':id,'method':method,**({'params':params} if params is not None else {})});deadline=time.monotonic()+20
 while time.monotonic()<deadline:
  if not s.select(timeout=1):continue
  line=p.stdout.readline()
  if not line:raise RuntimeError('EOF')
  r=json.loads(line)
  if r.get('id')==id:return r
 raise RuntimeError('timeout '+method)
try:
 req(1,'initialize',{'clientInfo':{'name':'paperclip-budget-read','version':'1'}});send({'method':'initialized','params':{}})
 rates=req(2,'account/rateLimits/read'); account=req(3,'account/read')
 if 'error' in rates:raise RuntimeError('Backend quota RPC rejected request: '+str(rates['error'].get('code')))
 raw=rates['result'];snapshot=raw['rateLimits'];primary=snapshot.get('primary') or {}
 result={'capturedAt':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':'Codex app-server account/rateLimits/read using current authenticated backend; no turns created','accountFingerprint':hashlib.sha256(str(raw.get('accountId','unknown')).encode()).hexdigest()[:16],'planType':snapshot.get('planType'),'ordinaryUsageAllowed':raw.get('ordinaryUsageAllowed'),'primary':primary,'secondary':snapshot.get('secondary'),'remainingPercent':100-primary['usedPercent'] if 'usedPercent' in primary else None,'hasCredits':snapshot.get('credits',{}).get('hasCredits'),'resetCreditsRedeemed':False}
 root=pathlib.Path('/Volumes/NVM/Paperclip/workspaces/tensor64/sco136');(root/'backend-quota.json').write_text(json.dumps(result,indent=2))
 with (root/'pacing.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
 print(json.dumps(result))
finally:
 p.stdin.close()
 try:p.wait(timeout=3)
 except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=3)
