#!/usr/bin/env python3
"""Global exact dedup across first matching shard in each Common Corpus folder."""
import concurrent.futures,hashlib,importlib.util,json,urllib.request
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('ccmeta',R/'count_cc_g4a_manifest_written_license_pass57.py');cc=importlib.util.module_from_spec(sp);sp.loader.exec_module(cc)
m=json.loads(cc.MANIFEST.read_text());paths=[f'common_corpus_{i}/subset_1_1.parquet' for i in range(1,11)];recs=[next(x for x in m['files'] if x['path']==p) for p in paths]
tp=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json');tok=Tokenizer.from_file(str(tp))
def scan(rec):
 url=cc.BASE+rec['path'];h=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60);size=int(h.headers['Content-Length']);h.close();fr=cc.RangeReader(url,size);pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'));local={};o={'path':rec['path'],'manifest_sha256':rec['sha256'],'bytes':size,'rows':0,'eligible_docs':0,'intra_duplicates':0,'pleias_tokens':0,'d640_tokens_intra_dedup':0}
 for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=512):
  d=b.to_pydict();o['rows']+=b.num_rows;hs=[];texts=[]
  for lang,typ,lic,pt,txt in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
   if lang=='English' and typ=='Written' and lic in ('Public Domain','CC0') and txt:
    o['eligible_docs']+=1;o['pleias_tokens']+=int(pt or 0);hh=hashlib.sha256(txt.encode()).digest()
    if hh in local:o['intra_duplicates']+=1
    else:local[hh]=0;hs.append(hh);texts.append(txt)
  if texts:
   for hh,e in zip(hs,tok.encode_batch(texts,add_special_tokens=False)):local[hh]=len(e.ids);o['d640_tokens_intra_dedup']+=len(e.ids)
 o['unique_docs_intra']=len(local);o['metadata_bytes_read']=fr.bytes
 return o,local
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:done=list(ex.map(scan,recs))
seen=set();gdocs=gtok=dup=0;per=[]
for o,docs in done:
 xd=xt=0
 for hh,n in docs.items():
  if hh in seen:dup+=1;xd+=1
  else:seen.add(hh);gdocs+=1;gtok+=n;xt+=n
 o['cross_shard_duplicate_docs']=xd;o['d640_tokens_after_global_exact_dedup']=xt;per.append(o)
out={'revision':'307910e4c5d040d6f318e6edf2a2b97849155771','tokenizer_sha256':hashlib.sha256(tp.read_bytes()).hexdigest(),'sample':'common_corpus_{1..10}/subset_1_1.parquet, one matched shard per collection folder','filter':'English + Written + exact PD/CC0; SHA256 exact text global across sampled ten shards','files':len(per),'selected_docs':sum(x['eligible_docs'] for x in per),'within_shard_duplicates':sum(x['intra_duplicates'] for x in per),'cross_shard_duplicate_docs':dup,'global_exact_unique_docs':gdocs,'d640_tokens_after_global_exact_dedup':gtok,'pleias_tokens_selected_rows':sum(x['pleias_tokens'] for x in per),'per_file':per,'caveat':'Convenience sample, not a random sample or full manifest estimate; no near-duplicate, source-family, quality or heldout filtering.'}
(R/'cc_exact_dedup_first_shard_each_folder_pass85.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
