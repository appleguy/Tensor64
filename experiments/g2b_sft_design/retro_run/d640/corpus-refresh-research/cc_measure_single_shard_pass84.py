#!/usr/bin/env python3
"""Measure a second Common Corpus shard subtype under frozen D640 tokenizer."""
import hashlib, importlib.util, json, urllib.request
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('ccmeta',R/'count_cc_g4a_manifest_written_license_pass57.py')
cc=importlib.util.module_from_spec(sp); sp.loader.exec_module(cc)
manifest=json.loads(cc.MANIFEST.read_text())
path='common_corpus_10/subset_1_1.parquet'
rec=next(x for x in manifest['files'] if x['path']==path)
tok_path=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
tok=Tokenizer.from_file(str(tok_path))
url=cc.BASE+path
head=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60)
size=int(head.headers['Content-Length']); head.close()
fr=cc.RangeReader(url,size); pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'))
seen={}; rows=selected=dups=pleias=d640=0; licrows={}
for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=512):
 d=b.to_pydict(); rows+=b.num_rows; todo=[]; hashes=[]
 for lang,typ,lic,pt,txt in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
  if lang=='English' and typ=='Written' and lic in ('Public Domain','CC0') and txt:
   selected+=1;pleias+=int(pt or 0);licrows[lic]=licrows.get(lic,0)+1
   h=hashlib.sha256(txt.encode('utf8')).digest()
   if h in seen: dups+=1
   else: seen[h]=0; hashes.append(h);todo.append(txt)
 if todo:
  for h,e in zip(hashes,tok.encode_batch(todo,add_special_tokens=False)):
   seen[h]=len(e.ids);d640+=len(e.ids)
out={'revision':'307910e4c5d040d6f318e6edf2a2b97849155771','path':path,'manifest_sha256':rec['sha256'],'compressed_bytes':size,'rows_read':rows,'selected_docs':selected,'within_shard_exact_duplicate_docs':dups,'exact_unique_docs':len(seen),'pleias_tokens_selected_rows':pleias,'d640_tokens_exact_unique_docs':d640,'license_rows':licrows,'tokenizer_sha256':hashlib.sha256(tok_path.read_bytes()).hexdigest(),'metadata_bytes_read':fr.bytes,'range_requests':fr.requests,'filter':'English AND Written AND exact license Public Domain or CC0; exact text SHA256 within shard; no near/source-family dedup or quality/heldout filtering'}
(R/'cc_measure_single_shard_pass84.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2))
