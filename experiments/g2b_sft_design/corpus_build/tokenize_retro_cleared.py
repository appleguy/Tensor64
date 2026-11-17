#!/usr/bin/env python3
"""Tokenize the locally available rights-cleared ArcadeRTFM and Pan Docs."""
import hashlib,json,unicodedata
from pathlib import Path
from tokenizers import Tokenizer
from tokenize_parquet import EXPECTED_SHA,NORMALIZATION_VERSION,TOKENIZER
ARCADE=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/arcadertfm_machines.json')
PANDOCS=Path('/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_full_20261011/cleaned_text')
OUT=Path('experiments/g2b_sft_design/corpus_build/data/tokenized')
def normalized(s): return unicodedata.normalize('NFC',s.replace('\r\n','\n').replace('\r','\n')).strip()
def emit(source,license_,rights,origin,text,ids):
 text=normalized(text);h=hashlib.sha256(text.encode()).hexdigest();doc=hashlib.sha256(f'{source}\\0{origin}'.encode()).hexdigest()
 return {'doc_id':doc,'source':source,'license':license_,'url_origin':origin,'rights_note':rights,'d640_tokens':len(ids),'content_hash':h,'dedup_cluster':None,'quality_score':None,'decontam_status':'pending','shard_offset':origin,'text_normalization':NORMALIZATION_VERSION}
def main():
 if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()!=EXPECTED_SHA:raise ValueError('D640 tokenizer SHA mismatch')
 tok=Tokenizer.from_file(str(TOKENIZER));OUT.mkdir(parents=True,exist_ok=True)
 arcade=json.loads(ARCADE.read_text());texts=[normalized(json.dumps(x,ensure_ascii=False,sort_keys=True)) for x in arcade];enc=tok.encode_batch(texts,add_special_tokens=False);dest=OUT/'arcadertfm_cc0.jsonl';count=total=0
 with dest.open('w') as f:
  for i,(record,text,e) in enumerate(zip(arcade,texts,enc)):
   sid=record.get('id',f'row-{i}');origin=f'https://arcadertfm.com/machines.json#{sid}'
   row=emit('arcadertfm_machines','CC0-1.0','CC0 covers this compiled machine database only; linked manuals excluded',origin,text,e.ids)
   row['shard_offset']=f'{ARCADE.resolve()}#record={i}';f.write(json.dumps(row,separators=(',',':'))+'\n');count+=1;total+=len(e.ids)
 print(json.dumps({'source':'arcadertfm_machines','docs':count,'d640_tokens':total,'output':str(dest)}))
 files=sorted(PANDOCS.glob('*.txt'));dest=OUT/'pandocs_cc0.jsonl';count=total=0
 with dest.open('w') as f:
  for path in files:
   text=normalized(path.read_text(encoding='utf-8'));ids=tok.encode(text,add_special_tokens=False).ids;origin=f'https://gbdev.io/pandocs/ ({path.name})'
   row=emit('pan_docs','CC0-1.0','Pan Docs public-domain declaration; frozen export repo has CC0 1.0 license',origin,text,ids)
   row['shard_offset']=f'{path.resolve()}#document';f.write(json.dumps(row,separators=(',',':'))+'\n');count+=1;total+=len(ids)
 print(json.dumps({'source':'pan_docs','docs':count,'d640_tokens':total,'output':str(dest)}))
if __name__=='__main__':main()
