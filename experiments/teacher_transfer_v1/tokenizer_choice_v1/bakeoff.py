#!/usr/bin/env python3
"""CPU tokenizer bakeoff; private source paths are intentionally not copied into git."""
import argparse, glob, hashlib, json, math, os, sys
from collections import Counter
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'g2b_tokenizer'))
from train import CONTROLS, byte_alphabet, records, build_from_iterator, file_sha
from tokenizers import Tokenizer
import choice
P=Path('/Volumes/NVM/Tensor64-Private/working')
TRAIN=P/'g2b_tokenizer_t50/p1-views-v1/TRAIN.jsonl'
TEACH=P/'teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json'
P1=ROOT/'g2b_tokenizer/p1_v1/tokenizer.json'
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=P/'tokenizer_choice_bakeoff_v3')
OUT=parser.parse_args().out
assert file_sha(TRAIN)=='d23ae76147b93e16b51d1b65b57254d3f39ff8615984957ce3eec3b4e6f87ec8'
assert file_sha(TEACH)=='623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7'
OUT.mkdir(parents=True,exist_ok=False)

def sha(s): return hashlib.sha256(s.encode()).hexdigest()

def get_panel(train_hashes):
 panel=[]; seen=set()
 p1=Tokenizer.from_file(str(P1)); p1.encode_special_tokens=True
 for path in sorted(glob.glob(str(P/'qa-pilot/shard1-snapshot-lead14/qualified-w*/accepted-pairs.jsonl'))):
  for line in open(path):
   x=json.loads(line); turns=x['turns']; text=' '.join(t[1] for t in turns if t[0]=='assistant'); n=len(p1.encode(text,add_special_tokens=False).ids)
   if x['voice']!='neutral' or x['source_sha256'] in train_hashes or not 24<=n<=64 or not text or sha(text) in seen: continue
   seen.add(sha(text)); panel.append(('qa',text,path,x['record_id']))
   if sum(a[0]=='qa' for a in panel)>=240: break
  if sum(a[0]=='qa' for a in panel)>=240: break
 for path in sorted(glob.glob(str(P/'qa-pilot/p2-luna-terra-clean-v1/units/*/ultra/reviewed-v*.json'))):
  d=json.load(open(path))
  if any(x.get('p2',{}).get('document_sha256') in train_hashes for x in d['drafts']['packet']['sources']): continue
  for c in d['drafts']['candidates']:
   text=' '.join(m['content'] for m in c['messages'] if m['role']=='assistant')
   if text and sha(text) not in seen:
    seen.add(sha(text)); panel.append(('ultra',text,path,c['candidate_id']))
 # Fail closed on exact document duplication against admitted training, then use
 # only TRAIN text to fit (never answers in this panel).
 return panel

def prefix(size):
 doc=json.loads(TEACH.read_text()); model=doc['model']; source=model['vocab']; specials={x['content'] for x in doc['added_tokens']}; selected=set(byte_alphabet().values()); merges=[]; cap=size-len(CONTROLS)
 for a,b in model['merges']:
  needed={a,b,a+b}-selected
  if (needed & specials) or not needed <= source.keys() or len(selected|needed)>cap: break
  selected.update(needed); merges.append([a,b])
 # filler tokens are source vocab rows only, do not introduce later merges.
 for token in sorted(source,key=source.get):
  if len(selected)==cap:break
  if token not in specials: selected.add(token)
 if len(selected)!=cap:raise ValueError('cannot fill')
 model['vocab']={**{x:i for i,x in enumerate(CONTROLS)},**{t:i+len(CONTROLS) for i,t in enumerate(sorted(selected,key=source.get))}}
 model['merges']=merges; model['unk_token']=None; model['ignore_merges']=False
 doc['added_tokens']=[dict(id=i,content=t,single_word=False,lstrip=False,rstrip=False,normalized=False,special=True) for i,t in enumerate(CONTROLS)]; doc['post_processor']=None
 return doc

def main():
 avoid=set()
 for path in glob.glob(str(P/'qa-pilot/p2-luna-terra-clean-v1/units/*/ultra/reviewed-v*.json')):
  d=json.load(open(path))
  avoid.update(x.get('p2',{}).get('document_sha256') for x in d['drafts']['packet']['sources'])
 fit=[]; train_hashes=set(); n=0
 for text in records(TRAIN):
  train_hashes.add(sha(text))
  if len(fit)<1500 and sha(text) not in avoid:fit.append(text)
  n+=1
 panel=get_panel({sha(t) for t in fit}); hashes={sha(t) for _,t,_,_ in panel}
 if hashes & train_hashes: raise ValueError('panel duplicates TRAIN document')
 panelhash=sha('\n'.join(sha(t) for _,t,_,_ in panel)); fithash=sha('\n'.join(sha(t) for t in fit))
 print('panel',Counter(x[0] for x in panel),'fit',len(fit),'train',n,flush=True)
 (OUT/'panel-manifest.json').write_text(json.dumps([{'group':g,'text_sha256':sha(t),'source':p,'id':i} for g,t,p,i in panel],indent=2))
 teacher=Tokenizer.from_file(str(TEACH)); teacher.encode_special_tokens=True
 teacher_tokens=[teacher.encode(t,add_special_tokens=False) for _,t,_,_ in panel]
 candidates=[('p1',P1,'no')]
 for size in (4096,8192,12288,16384,24576,32768):
  path=OUT/f'ind-{size}'
  if not path.exists():
   print('training',size,flush=True); build_from_iterator(iter(fit),path,{'train_view_sha256':file_sha(TRAIN),'sample_sha256':fithash,'documents':len(fit)},size)
  candidates.append((f'ind-{size}',path/'tokenizer.json','no'))
 for size in (8192,16384,32768):
  path=OUT/f'prefix-{size}.json'
  if not path.exists():path.write_text(json.dumps(prefix(size),ensure_ascii=False))
  candidates.append((f'prefix-{size}',path,'prefix*'))
 path=OUT/'closed-16384.json'
 if not path.exists():
  print('building closure',flush=True);path.write_text(json.dumps(choice.build(TEACH,fit[:100],16384),ensure_ascii=False))
 candidates.append(('closed-16384',path,'no'))
 result=[]
 for name,path,exact in candidates:
  t=Tokenizer.from_file(str(path));t.encode_special_tokens=True; vocab=t.get_vocab(); lengths=[]; tb=0; count=0; totalbytes=0; groups=Counter()
  for (group,text,_,_), tt in zip(panel,teacher_tokens):
   enc=t.encode(text,add_special_tokens=False); ids=enc.ids
   if t.decode(ids,skip_special_tokens=False)!=text: raise ValueError(f'roundtrip {name}')
   lengths.append(len(ids));totalbytes+=len(text.encode());spans=set(zip(enc.offsets,enc.tokens));tb+=sum((off,token) in spans for off,token in zip(tt.offsets,tt.tokens));count+=len(tt.ids);groups[group]+=len(ids)
  v=t.get_vocab_size(); avg=sum(lengths)/len(lengths); head=44.152*v/16384; sampler=145*v/16384; ms=1032+(head-44.152)+sampler
  result.append(dict(name=name,vocab=v,sha256=file_sha(path),avg=avg,tokens_per_byte=sum(lengths)/totalbytes,p95=sorted(lengths)[math.ceil(.95*len(lengths))-1],teacher_whole=tb/count,teacher_per_student=count/sum(lengths),head_ms=head,sampler_ms=sampler,ms_token=ms,ms_answer=ms*avg,subset=exact,group_tokens=dict(groups)))
  print(name,round(avg,3),round(ms*avg),flush=True)
 result.sort(key=lambda x:x['ms_answer'])
 output={'train_sha256':file_sha(TRAIN),'fit_sha256':fithash,'fit_docs':len(fit),'panel_sha256':panelhash,'panel_counts':dict(Counter(x[0] for x in panel)),'panel_bytes':sum(len(t.encode()) for _,t,_,_ in panel),'candidates':result}
 (OUT/'measurements.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
