import importlib.util,json,hashlib,concurrent.futures
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
R=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/retro_run/d640/corpus-refresh-research'); TOK=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
s=importlib.util.spec_from_file_location('m',R/'count_cc_g4a_manifest_written_license_pass57.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
manifest=json.loads(m.MANIFEST.read_text()); paths=[f'common_corpus_{i}/subset_100_2.parquet' for i in (2,3,4)]; recs=[next(x for x in manifest['files'] if x['path']==p) for p in paths]
def scan(rec):
 import urllib.request
 url=m.BASE+rec['path'];h=urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60);size=int(h.headers['Content-Length']);h.close();fr=m.RangeReader(url,size);pf=pq.ParquetFile(pa.PythonFile(fr,mode='r'))
 out={'path':rec['path'],'manifest_sha256':rec['sha256'],'shard_bytes':size,'rows_read':0,'selected_docs':0,'unique_exact_docs':0,'exact_duplicate_docs':0,'pleias_tokens':0,'d640_tokens_pre_exact_doc_dedup':0,'d640_tokens_post_exact_doc_dedup':0,'metadata_bytes_read':0,'range_requests':0,'licenses_rows':{}}
 seen=set()
 for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=512):
  d=b.to_pydict();out['rows_read']+=b.num_rows; keep=[]
  for lang,typ,lic,pt,txt in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
   if lang=='English' and typ=='Written' and lic in ('Public Domain','CC0') and txt:
    out['selected_docs']+=1;out['pleias_tokens']+=int(pt or 0);out['licenses_rows'][lic]=out['licenses_rows'].get(lic,0)+1
    h=hashlib.sha256(txt.encode('utf-8')).digest()
    if h in seen:out['exact_duplicate_docs']+=1
    else:seen.add(h);keep.append(txt)
  if keep:
   enc=TOK.encode_batch(keep,add_special_tokens=False); n=sum(len(e.ids) for e in enc);out['d640_tokens_pre_exact_doc_dedup']+=n;out['d640_tokens_post_exact_doc_dedup']+=n
 out['unique_exact_docs']=len(seen);out['metadata_bytes_read']=fr.bytes;out['range_requests']=fr.requests;return out
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex: results=list(ex.map(scan,recs))
out={'tokenizer_sha256':hashlib.sha256(Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json').read_bytes()).hexdigest(),'method':'D640 tokenizer batch encode no special tokens; exact text SHA256 duplicate document removal within each shard; English Written exact Public Domain/CC0 filter','results':results}
(R/'cc_shard_samples_pass60.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
