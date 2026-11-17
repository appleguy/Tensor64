#!/usr/bin/env python3
"""Exact 13-token overlap scan using vectorized candidate shingles; hash hits are tuple-verified."""
import hashlib,importlib.util,json,urllib.request
from pathlib import Path
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent;E=Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1');H=Path('/Volumes/Vault/Tensor64/b-913l8-refresh/evals/heldout200.jsonl');T=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
s=importlib.util.spec_from_file_location('cc','/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/retro_run/d640/corpus-refresh-research/count_cc_g4a_manifest_written_license_pass57.py');cc=importlib.util.module_from_spec(s);s.loader.exec_module(cc)
tok=Tokenizer.from_file(str(T));names=['heldout200.jsonl','loop_eval_questions95.jsonl','fixed95_references.jsonl','panel391.jsonl','blind_screen_128_prompts.jsonl'];ref={}
def texts(row):
 out=[v for k in ('question','prompt','answer','neutral_reference','ultra_reference','source_passage','reference') if isinstance((v:=row.get(k)),str) and v.strip()]
 q=row.get('question') or row.get('prompt');a=row.get('answer') or row.get('neutral_reference') or row.get('ultra_reference')
 if q and a:out.append(q+' '+a)
 return out
for i,n in enumerate(names):
 p=H if n=='heldout200.jsonl' else E/n
 with p.open() as f:
  for line in f:
   for text in texts(json.loads(line)):
    ids=tok.encode(text,add_special_tokens=False).ids
    for j in range(max(0,len(ids)-12)):ref.setdefault(tuple(ids[j:j+13]),set()).add(i)
# Pass87 adds the available Vault heldout200 artifact.
# A single random odd 64-bit linear fingerprint is only an index: every match is verified against the full 13-token tuple.
rng=np.random.default_rng(640);coef=rng.integers(0,2**64,size=13,dtype=np.uint64);refhash={}
for t,ev in ref.items():h=int(np.sum(np.asarray(t,dtype=np.uint64)*coef,dtype=np.uint64));refhash.setdefault(h,[]).append((t,ev))
hkeys=np.array(sorted(refhash),dtype=np.uint64)
print('reference shingle counts',len(ref),dict(zip(names,[sum(i in e for e in ref.values()) for i in range(4)])),flush=True)
m=json.loads(cc.MANIFEST.read_text());recs=[next(x for x in m['files'] if x['path']==f'common_corpus_{i}/subset_1_1.parquet') for i in range(10,11)]
res={'revision':'307910e4c5d040d6f318e6edf2a2b97849155771','tokenizer_sha256':hashlib.sha256(T.read_bytes()).hexdigest(),'sample':[x['path'] for x in recs],'method':'exact contiguous 13-token D640 shingles, doc-boundary preserving; vectorized 64-bit fingerprints used as index, all candidate hits tuple-verified; English Written exact PD/CC0; four sealed eval files','reference_files':names,'reference_unique_shingles':len(ref),'eligible_docs':0,'candidate_d640_tokens':0,'hit_doc_count_by_eval_file':dict.fromkeys(names,0),'hit_docs':[],'per_file':[]}
for rec in recs:
 url=cc.BASE+rec['path'];q=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60);size=int(q.headers['Content-Length']);q.close();fr=cc.RangeReader(url,size);pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'));fo={'path':rec['path'],'sha256':rec['sha256'],'eligible_docs':0,'candidate_tokens':0,'hit_docs':0}
 for b in pf.iter_batches(columns=['language','language_type','license','identifier','text'],batch_size=64):
  d=b.to_pydict()
  for lang,typ,lic,ident,text in zip(d['language'],d['language_type'],d['license'],d['identifier'],d['text']):
   if lang!='English' or typ!='Written' or lic not in ('Public Domain','CC0') or not text:continue
   ids=tok.encode(text,add_special_tokens=False).ids;res['eligible_docs']+=1;fo['eligible_docs']+=1;res['candidate_d640_tokens']+=len(ids);fo['candidate_tokens']+=len(ids);hits=set()
   for start in range(0,max(0,len(ids)-12),65536):
    arr=np.asarray(ids[start:start+65536+12],dtype=np.uint64)
    if len(arr)<13:continue
    windows=sliding_window_view(arr,13);hs=np.sum(windows*coef,axis=1,dtype=np.uint64);pos=np.searchsorted(hkeys,hs);ok=pos<len(hkeys);ix=np.flatnonzero(ok);ix=ix[hkeys[pos[ix]]==hs[ix]]
    for j in ix:
     cand=tuple(int(x) for x in windows[j]);bucket=refhash.get(int(hs[j]),())
     for rt,ev in bucket:
      if cand==rt:hits.update(ev)
   if hits:
    fo['hit_docs']+=1;res['hit_docs'].append({'identifier':ident,'eval_files':[names[i] for i in sorted(hits)]})
    for i in hits:res['hit_doc_count_by_eval_file'][names[i]]+=1
 res['per_file'].append(fo);res['metadata_bytes_read']=res.get('metadata_bytes_read',0)+fr.bytes
 print('finished',rec['path'],fo,flush=True)
(R/'cc_first_shard_decontam_pass87.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in res.items() if k not in ('hit_docs','per_file')},indent=2))
