import importlib.util, hashlib, json, time
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
repo=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
research=repo/'experiments/g2b_sft_design/retro_run/d640/corpus-refresh-research'
spec=importlib.util.spec_from_file_location('scan',research/'count_cc_g4a_manifest_written_license_pass57.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
manifest=json.loads(m.MANIFEST.read_text()); path='common_corpus_1/subset_100_2.parquet'; rec=next(x for x in manifest['files'] if x['path']==path)
tok=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
url=m.BASE+path
h=__import__('urllib.request').request.urlopen(__import__('urllib.request').request.Request(url,method='HEAD'),timeout=60); size=int(h.headers['Content-Length']);h.close()
f=m.RangeReader(url,size); pf=pq.ParquetFile(pa.PythonFile(f,mode='r'))
result={'source':url,'revision':m.BASE.split('/')[-2],'path':path,'manifest_sha256':rec['sha256'],'shard_bytes':size,'tokenizer_path':'/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json','tokenizer_sha256':'27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611','rows_read':0,'selected_docs':0,'exact_duplicate_docs':0,'pleias_tokens':0,'d640_tokens_pre_exact_doc_dedup':0,'d640_tokens_post_exact_doc_dedup':0,'metadata_bytes_read':0,'range_requests':0}
seen=set(); licenses={}
for b in pf.iter_batches(columns=['language','language_type','license','token_count','text'],batch_size=256):
 d=b.to_pydict(); result['rows_read']+=b.num_rows
 for lang,typ,lic,pt,text in zip(d['language'],d['language_type'],d['license'],d['token_count'],d['text']):
  if lang!='English' or typ!='Written' or lic not in ('Public Domain','CC0') or not text: continue
  result['selected_docs']+=1; result['pleias_tokens']+=int(pt or 0); licenses[lic]=licenses.get(lic,0)+1
  ids=tok.encode(text,add_special_tokens=False).ids; n=len(ids);result['d640_tokens_pre_exact_doc_dedup']+=n
  key=hashlib.sha256(text.encode('utf-8')).digest()
  if key in seen: result['exact_duplicate_docs']+=1;continue
  seen.add(key);result['d640_tokens_post_exact_doc_dedup']+=n
result['licenses_rows']=licenses;result['metadata_bytes_read']=f.bytes;result['range_requests']=f.requests;result['unique_exact_texts']=len(seen)
out=research/'cc_sample_d640_tokenization_pass58.json';out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))
