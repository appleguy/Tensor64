#!/usr/bin/env python3
"""Range-read only language/license/token_count columns for pinned G4a shards."""
from __future__ import annotations
import concurrent.futures, io, json, time, urllib.request
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
MANIFEST=Path('/Volumes/NVM/Tensor64-Private/working/sco292_demo_dryrun_v1/clean-source-v1/experiments/t64_quality/g4a_fetch_list_cc_v1.json')
BASE='https://huggingface.co/datasets/PleIAs/common_corpus/resolve/307910e4c5d040d6f318e6edf2a2b97849155771/'
OUT=ROOT/'cc_g4a_manifest_written_license_pass57.json'
class RangeReader(io.RawIOBase):
 def __init__(self,url,size): self.url=url; self.size=size; self.pos=0; self.bytes=0; self.requests=0
 def readable(self): return True
 def seekable(self): return True
 def tell(self): return self.pos
 def seek(self,o,w=0): self.pos=o if w==0 else self.pos+o if w==1 else self.size+o; return self.pos
 def read(self,n=-1):
  if n is None or n<0: n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0: return b''
  err=None
  for attempt in range(3):
   try:
    req=urllib.request.Request(self.url,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}','User-Agent':'Tensor64-readonly-corpus-audit/1.0'})
    with urllib.request.urlopen(req,timeout=60) as r:
     if r.status!=206: raise IOError(f'expected HTTP 206 got {r.status}')
     data=r.read()
    break
   except Exception as e:
    err=e
    if attempt==2: raise
    time.sleep(1+attempt*2)
  if len(data)>n: raise IOError(f'range returned {len(data)} bytes, expected <= {n}')
  self.bytes+=len(data); self.requests+=1; self.pos+=len(data); return data
 def readinto(self,b):
  data=self.read(len(b)); b[:len(data)]=data; return len(data)

def scan(rec):
 path=rec['path']; url=BASE+path
 h=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60)
 size=int(h.headers['Content-Length']); h.close()
 f=RangeReader(url,size); p=pq.ParquetFile(pa.PythonFile(f,mode='r'))
 fields=set(p.schema.names)
 need={'language','language_type','license','token_count'}
 if not need<=fields: raise ValueError(f'{path}: missing {sorted(need-fields)}')
 rows=0; missing=0; total=0; en=0; en_written=0; en_pd=0; en_pdcc0=0
 lic=Counter(); licrows=Counter(); written_lic=Counter(); written_licrows=Counter()
 for b in p.iter_batches(columns=['language','language_type','license','token_count'],batch_size=25000):
  d=b.to_pydict(); rows+=b.num_rows
  for lang,ltype,license_,tok in zip(d['language'],d['language_type'],d['license'],d['token_count']):
   if tok is None: missing+=1; continue
   tok=int(tok); total+=tok
   if lang=='English':
    en+=tok; lic[license_ or '']+=tok; licrows[license_ or '']+=1
    if ltype=='Written':
     en_written+=tok; written_lic[license_ or '']+=tok; written_licrows[license_ or '']+=1
    if license_=='Public Domain': en_pd+=tok
    if license_ in ('Public Domain','CC0'): en_pdcc0+=tok
 return {'path':path,'manifest_sha256':rec['sha256'],'compressed_bytes':size,'rows_expected':p.metadata.num_rows,'rows_read':rows,'missing_token_count':missing,'pleias_tokens':total,'english_tokens':en,'english_written_tokens':en_written,'english_public_domain_tokens':en_pd,'english_exact_pd_cc0_tokens':en_pdcc0,'english_license_tokens':dict(lic),'english_license_rows':dict(licrows),'english_written_license_tokens':dict(written_lic),'english_written_license_rows':dict(written_licrows),'metadata_bytes_read':f.bytes,'range_requests':f.requests}

def main():
 manifest=json.loads(MANIFEST.read_text()); files=[x for x in manifest['files'] if x['name']=='common_corpus']
 results=[]; errors=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  futures={ex.submit(scan,x):x for x in files}
  for f in concurrent.futures.as_completed(futures):
   rec=futures[f]
   try: results.append(f.result())
   except Exception as e: errors.append({'path':rec.get('path'),'error':str(e)})
 results.sort(key=lambda x:x['path'])
 def summed(key): return sum(x[key] for x in results)
 license_tokens=Counter(); license_rows=Counter(); written_license_tokens=Counter(); written_license_rows=Counter()
 for x in results:
  license_tokens.update(x['english_license_tokens']); license_rows.update(x['english_license_rows']); written_license_tokens.update(x['english_written_license_tokens']); written_license_rows.update(x['english_written_license_rows'])
 out={'source':'G4a fetch manifest; repo PleIAs/common_corpus; revision 307910e4c5d040d6f318e6edf2a2b97849155771','manifest_files':len(files),'files_success':len(results),'files_failed':len(errors),'errors':errors,'rows':summed('rows_read'),'pleias_tokens':summed('pleias_tokens'),'english_tokens':summed('english_tokens'),'english_written_tokens':summed('english_written_tokens'),'english_public_domain_tokens':summed('english_public_domain_tokens'),'english_exact_pd_cc0_tokens':summed('english_exact_pd_cc0_tokens'),'metadata_bytes_read':summed('metadata_bytes_read'),'range_requests':summed('range_requests'),'english_license_tokens':dict(license_tokens.most_common()),'english_license_rows':dict(license_rows.most_common()),'english_written_license_tokens':dict(written_license_tokens.most_common()),'english_written_license_rows':dict(written_license_rows.most_common()),'per_file':results}
 OUT.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:v for k,v in out.items() if k not in ('per_file','english_license_tokens','english_license_rows')},indent=2))
 print('English license tokens',json.dumps(dict(license_tokens.most_common()),ensure_ascii=False))
 if errors: raise SystemExit(1)
if __name__=='__main__': main()
