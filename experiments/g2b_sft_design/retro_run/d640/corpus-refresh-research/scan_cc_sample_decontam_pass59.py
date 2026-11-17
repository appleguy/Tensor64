import importlib.util,json,hashlib,time
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/retro_run/d640/corpus-refresh-research'); E=Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1'); T=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
s=importlib.util.spec_from_file_location('scan',R/'count_cc_g4a_manifest_written_license_pass57.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
TOK=Tokenizer.from_file(str(T)); names=['loop_eval_questions95.jsonl','fixed95_references.jsonl','panel391.jsonl','blind_screen_128_prompts.jsonl']; sets=[set() for _ in names]; allhash=set()
def fields(row):
 out=[]
 for k in ('question','prompt','answer','neutral_reference','ultra_reference','source_passage','reference'):
  v=row.get(k)
  if isinstance(v,str) and v.strip():out.append(v)
 q=row.get('question') or row.get('prompt'); a=row.get('answer') or row.get('neutral_reference') or row.get('ultra_reference')
 if q and a:out.append(q+' '+a)
 return out
for fi,fn in enumerate(names):
 with (E/fn).open() as f:
  for i,line in enumerate(f):
   row=json.loads(line)
   for text in fields(row):
    ids=TOK.encode(text,add_special_tokens=False).ids
    for j in range(len(ids)-12):
     t=tuple(ids[j:j+13]);sets[fi].add(t);allhash.add(t)
print('eval 13grams',len(allhash),[len(x) for x in sets],flush=True)
q=np.array(sorted({int(x) for t in allhash for x in [np.uint64(0)]}),dtype=np.uint64) if False else None
# Keep exact tuple set membership; reference pool is bounded sealed eval only.
manifest=json.loads(m.MANIFEST.read_text());rec=next(x for x in manifest['files'] if x['path']=='common_corpus_1/subset_100_2.parquet');url=m.BASE+rec['path']
import urllib.request
h=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60);size=int(h.headers['Content-Length']);h.close();fr=m.RangeReader(url,size);pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'))
result={'path':rec['path'],'manifest_sha256':rec['sha256'],'tokenizer_sha256':hashlib.sha256(T.read_bytes()).hexdigest(),'method':'exact contiguous 13-D640-token shingle; doc-boundary preserving; only English Written exact PD/CC0 docs; every candidate shingle checked against all fields (and question+answer pair) in four sealed eval files','eval_files':names,'eligible_docs':0,'candidate_tokens':0,'hit_docs':[],'hit_doc_count_by_eval_file':dict.fromkeys(names,0),'metadata_bytes_read':0,'range_requests':0}
for b in pf.iter_batches(columns=['language','language_type','license','identifier','text'],batch_size=128):
 d=b.to_pydict()
 for lang,typ,lic,ident,text in zip(d['language'],d['language_type'],d['license'],d['identifier'],d['text']):
  if lang!='English' or typ!='Written' or lic not in ('Public Domain','CC0') or not text:continue
  result['eligible_docs']+=1;enc=TOK.encode(text,add_special_tokens=False);ids=enc.ids;result['candidate_tokens']+=len(ids);hitmask=0
  for j in range(len(ids)-12):
   sh=tuple(ids[j:j+13])
   for fi,ss in enumerate(sets):
    if sh in ss: hitmask|=1<<fi
  if hitmask:
   result['hit_docs'].append({'identifier':ident,'eval_files':[names[i] for i in range(4) if hitmask&(1<<i)]})
   for i,n in enumerate(names):
    if hitmask&(1<<i):result['hit_doc_count_by_eval_file'][n]+=1
result['metadata_bytes_read']=fr.bytes;result['range_requests']=fr.requests;R.joinpath('cc_sample_decontam_pass59.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))
