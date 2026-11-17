#!/usr/bin/env python3
"""Measure the missing 6th of 10 subset_100_2 shards from the G4a 320-shard manifest."""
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
chosen=[next(x for x in manifest['files'] if x['path']=='common_corpus_6/subset_100_2.parquet')]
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
out={'seed':'single missing index 6','tokenizer_sha256':hashlib.sha256(tok_path.read_bytes()).hexdigest(),'selection':'the previously unmeasured common_corpus_6/subset_100_2.parquet shard; completes the 10 matching subset_100_2 paths in the pinned 320-shard manifest','filter':'language English; type Written; exact license Public Domain or CC0; exact-text SHA-256 dedup within each shard only','results':results}
(R/'cc_shard6_measurement_pass70.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
