#!/usr/bin/env python3
"""Reconstruct and re-tokenize current P2 SQLite documents under frozen D640."""
import argparse, hashlib, json, sqlite3, unicodedata
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from tokenize_parquet import EXPECTED_SHA, NORMALIZATION_VERSION, TOKENIZER


def normalized(text): return unicodedata.normalize('NFC',text.replace('\r\n','\n').replace('\r','\n')).strip()
def main():
 p=argparse.ArgumentParser();p.add_argument('--db',type=Path,default=Path('/Volumes/Vault/Tensor64/b-913l8-refresh/p2.sqlite'));p.add_argument('--tokenizer16',type=Path,default=Path('/Volumes/Vault/Tensor64/b-913l8-refresh/tokenizer.json'));p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=2048);a=p.parse_args()
 d640bytes=TOKENIZER.read_bytes();sha=hashlib.sha256(d640bytes).hexdigest()
 if sha!=EXPECTED_SHA: raise ValueError('frozen D640 tokenizer changed')
 t64=Tokenizer.from_file(str(TOKENIZER));t16=Tokenizer.from_file(str(a.tokenizer16))
 con=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True); total=con.execute('select count(*) from documents').fetchone()[0]
 rng=np.random.default_rng(1996);held=set(int(x) for x in rng.permutation(total)[:1000])
 a.output.parent.mkdir(parents=True,exist_ok=True); rows=docs=tokens=0
 with a.output.open('w',encoding='utf-8') as out:
  cur=con.execute('select ordinal,doc_id,source,source_family,topic,original_sha256,tokens from documents order by ordinal')
  while True:
   batch=cur.fetchmany(a.batch_size)
   if not batch: break
   texts=[]
   for ordinal,doc_id,source,family,topic,origsha,blob in batch:
    ids=np.frombuffer(blob,dtype='<u2')
    if len(ids)>=2 and int(ids[0])==0 and int(ids[-1])==1: ids=ids[1:-1]
    texts.append(normalized(t16.decode(ids.tolist(),skip_special_tokens=False)))
   encs=t64.encode_batch(texts,add_special_tokens=False)
   for row,text,enc in zip(batch,texts,encs):
    ordinal,doc_id,source,family,topic,origsha,_=row
    digest=hashlib.sha256(text.encode()).hexdigest()
    rec={'doc_id':doc_id,'source':'current_p2:'+source,'source_family':family,'topic':topic,'license':None,
         'url_origin':None,'rights_note':'legacy P2 source-level rights/admission details not embedded in this SQLite row; carry forward only after provenance review',
         'd640_tokens':len(enc.ids),'content_hash':digest,'source_original_sha256':origsha,
         'dedup_cluster':None,'quality_score':None,'decontam_status':'pending',
         'shard_offset':f'{a.db.resolve()}#documents.ordinal={ordinal}','text_normalization':NORMALIZATION_VERSION,
         'split':'validation' if ordinal in held else 'train'}
    out.write(json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n');docs+=1;tokens+=len(enc.ids)
    rows+=1
   if rows%100000< a.batch_size: print(json.dumps({'rows':rows,'docs':docs,'d640_tokens':tokens}),flush=True)
 print(json.dumps({'rows':rows,'docs':docs,'d640_tokens':tokens,'tokenizer_sha256':sha,'db':str(a.db),'output':str(a.output)}))
if __name__=='__main__':main()
