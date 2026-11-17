#!/usr/bin/env python3
"""Exact global document de-dup across all ten subset_100_2 Common Corpus shards in G4a."""
from __future__ import annotations
import concurrent.futures, hashlib, importlib.util, json, urllib.request
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('ccmeta',R/'count_cc_g4a_manifest_written_license_pass57.py')
cc=importlib.util.module_from_spec(sp);sp.loader.exec_module(cc)
manifest=json.loads(cc.MANIFEST.read_text())
paths=[f'common_corpus_{i}/subset_100_2.parquet' for i in range(1,11)]
recs=[next(x for x in manifest['files'] if x['path']==p) for p in paths]
tok_path=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json'); tok=Tokenizer.from_file(str(tok_path))
def scan(rec):
 url=cc.BASE+rec['path']; q=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60);size=int(q.headers['Content-Length']);q.close()
 fr=cc.RangeReader(url,size);pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'))
 local={};o={'path':rec['path'],'manifest_sha256':rec['sha256'],'shard_bytes':size,'rows_read':0,'selected_docs':0,'unique_exact_docs':0,'intra_shard_duplicate_docs':0,'pleias_tokens':0,'license_rows':{},'d640_tokens_after_intra_shard_dedup':0}
 for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=512):
  d=b.to_pydict();o['rows_read']+=b.num_rows; hs=[];texts=[]
  for lang,typ,lic,pt,txt in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
   if lang=='English' and typ=='Written' and lic in ('Public Domain','CC0') and txt:
    o['selected_docs']+=1;o['pleias_tokens']+=int(pt or 0);o['license_rows'][lic]=o['license_rows'].get(lic,0)+1
    h=hashlib.sha256(txt.encode('utf-8')).digest()
    if h in local:o['intra_shard_duplicate_docs']+=1
    else:local[h]=None;hs.append(h);texts.append(txt)
  if texts:
   enc=tok.encode_batch(texts,add_special_tokens=False)
   for h,e in zip(hs,enc):local[h]=len(e.ids);o['d640_tokens_after_intra_shard_dedup']+=len(e.ids)
 o['unique_exact_docs']=len(local);o['metadata_bytes_read']=fr.bytes;o['range_requests']=fr.requests
 return o,local
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex: done=list(ex.map(scan,recs))
seen=set(); global_tokens=0;global_docs=0;crossdup=0;per=[]
for o,docs in done:
 n_tok=0;n_dup=0
 for h,n in docs.items():
  if h in seen:n_dup+=1;crossdup+=1
  else:seen.add(h);global_docs+=1;global_tokens+=n;n_tok+=n
 o['global_duplicate_docs_against_earlier_shards']=n_dup;o['d640_tokens_after_global_exact_dedup']=n_tok
 per.append(o)
assert sum(x['d640_tokens_after_global_exact_dedup'] for x in per)==global_tokens
out={'revision':'307910e4c5d040d6f318e6edf2a2b97849155771','tokenizer_sha256':hashlib.sha256(tok_path.read_bytes()).hexdigest(),'sample':'all ten subset_100_2 parquet files present in the G4a selected 320-shard manifest','filter':'English AND Written AND exact license Public Domain or CC0; SHA-256 exact document dedup within and across the ten files','unique_doc_tokens':'D640 tokenizer, no special tokens; exact documents counted once globally; no near-dedup or source-family dedup','selected_docs':sum(o['selected_docs'] for o,_ in done),'within_shard_duplicates':sum(o['intra_shard_duplicate_docs'] for o,_ in done),'cross_shard_exact_duplicate_docs':crossdup,'global_exact_unique_docs':global_docs,'pleias_tokens_before_exact_text_dedup':sum(o['pleias_tokens'] for o,_ in done),'d640_tokens_after_global_exact_doc_dedup':global_tokens,'total_shard_bytes':sum(o['shard_bytes'] for o,_ in done),'results':per}
(R/'cc_exact_dedup_subset1002_pass70.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
