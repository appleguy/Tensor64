#!/usr/bin/env python3
"""Seeded additional Common Corpus D640 shard sample; never a global capacity claim."""
from __future__ import annotations
import concurrent.futures, hashlib, importlib.util, json, random, urllib.request
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('ccmeta', R/'count_cc_g4a_manifest_written_license_pass57.py')
cc=importlib.util.module_from_spec(sp); sp.loader.exec_module(cc)
manifest=json.loads(cc.MANIFEST.read_text())
files=[x for x in manifest['files'] if x['path'].endswith('/subset_100_2.parquet') and x['path'] not in {f'common_corpus_{i}/subset_100_2.parquet' for i in range(1,5)}]
random.Random(20261117).shuffle(files); chosen=sorted(files[:5],key=lambda x:x['path'])
tok_path=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
tok=Tokenizer.from_file(str(tok_path))
def scan(rec):
 url=cc.BASE+rec['path']; q=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60); size=int(q.headers['Content-Length']); q.close()
 fr=cc.RangeReader(url,size); pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'))
 seen=set(); o={'path':rec['path'],'manifest_sha256':rec['sha256'],'shard_bytes':size,'rows_read':0,'selected_docs':0,'unique_exact_docs':0,'exact_duplicate_docs':0,'pleias_tokens':0,'d640_tokens_exact_docs':0,'license_rows':{}}
 for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=512):
  d=b.to_pydict(); o['rows_read']+=b.num_rows; batch=[]
  for lang,typ,lic,pt,txt in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
   if lang=='English' and typ=='Written' and lic in ('Public Domain','CC0') and txt:
    o['selected_docs']+=1; o['pleias_tokens']+=int(pt or 0); o['license_rows'][lic]=o['license_rows'].get(lic,0)+1
    h=hashlib.sha256(txt.encode()).digest()
    if h in seen:o['exact_duplicate_docs']+=1
    else:seen.add(h);batch.append(txt)
  if batch:o['d640_tokens_exact_docs']+=sum(len(e.ids) for e in tok.encode_batch(batch,add_special_tokens=False))
 o['unique_exact_docs']=len(seen);o['metadata_bytes_read']=fr.bytes;o['range_requests']=fr.requests;return o
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex: results=list(ex.map(scan,chosen))
out={'seed':20261117,'tokenizer_sha256':hashlib.sha256(tok_path.read_bytes()).hexdigest(),'selection':'five seeded random manifest shards ending subset_100_2.parquet, excluding indices 1-4 measured in prior passes','filter':'language English; type Written; exact license Public Domain or CC0; exact-text SHA-256 dedup within each shard only','results':results}
(R/'cc_random_shard_sample_pass70.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
