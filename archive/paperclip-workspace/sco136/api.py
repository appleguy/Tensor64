import os,json,subprocess,pathlib
BASE=os.environ['PAPERCLIP_API_URL'].rstrip('/').removesuffix('/api')
def api(method,path,data=None):
 args=['curl','-sS','-X',method,'-H','Authorization: Bearer '+os.environ['PAPERCLIP_API_KEY'],'-H','X-Paperclip-Run-Id: '+os.environ['PAPERCLIP_RUN_ID'],'-H','Content-Type: application/json','-w','\n%{http_code}',BASE+path]
 p=subprocess.run(args+(['--data-binary','@-'] if data is not None else []),input=json.dumps(data) if data is not None else None,capture_output=True,text=True)
 body,code=p.stdout.rsplit('\n',1)
 if not 200<=int(code)<300: raise RuntimeError(str(code)+' '+body[:1200])
 return json.loads(body) if body else None
