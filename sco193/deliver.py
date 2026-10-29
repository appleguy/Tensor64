"""Task-scoped artifact packaging and Paperclip document delivery, stdlib only."""
from pathlib import Path
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

r=Path(__file__).resolve().parent
if sys.argv[1]=='package':
    files=sorted(p for p in r.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS','SCO-194-UNCLEAN-analytic-audit.zip'] and 'delivery' not in p.parts and '__pycache__' not in p.parts)
    (r/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(r))+'\n' for p in files))
    archive=r/'SCO-194-UNCLEAN-analytic-audit.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files+[r/'SHA256SUMS']:
            info=zipfile.ZipInfo(str(p.relative_to(r)),date_time=(2026,10,29,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
    print(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [r/'report.md',r/'accounting.json',r/'source_manifest.json',archive]},indent=2))
elif sys.argv[1]=='document':
    root=os.environ['PAPERCLIP_API_URL']+'/api/issues/'+os.environ['PAPERCLIP_TASK_ID']
    headers={'Authorization':'Bearer '+os.environ['PAPERCLIP_API_KEY'],
             'Content-Type':'application/json','X-Paperclip-Run-Id':os.environ['PAPERCLIP_RUN_ID']}
    body=(r/'report.md').read_text()
    payload={'title':'Arch A text-diffusion accounting — ANALYTIC / UNCLEAN','format':'markdown','body':body,'baseRevisionId':None}
    req=urllib.request.Request(root+'/documents/report',headers=headers,data=json.dumps(payload).encode(),method='PUT')
    with urllib.request.urlopen(req) as response:
        saved=json.load(response)
    assert saved['body']==body and saved['latestRevisionId'] and saved['key']=='report'
    (r/'delivery').mkdir(exist_ok=True)
    (r/'delivery/report_receipt.json').write_text(json.dumps(saved,indent=2)+'\n')
    print(json.dumps({'key':saved['key'],'latestRevisionId':saved['latestRevisionId'],'link':'/SCO/issues/SCO-194#document-report'},indent=2))
else:
    raise ValueError('expected package or document')
