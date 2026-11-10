#!/usr/bin/env python3
"""Freeze inputs, cap author styles, add real stories, refit one 12K BPE."""
import collections,glob,hashlib,json,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'g2b_tokenizer'))
from train import build_from_iterator,file_sha
V=Path('/Volumes/Vault/Agentic/Tensor64/working');Q=Path('/Volumes/NVM/Tensor64-Private/working/qa-pilot');P=Path('/Volumes/NVM/Tensor64-Private/working')
OLD=V/'tokenizer_choice_v2'; OUT=V/'tokenizer_control_v1'/'refit-v3'; BIN=V/'t64q1/data_nr/train_tinystories.bin'; TOK=V/'t64q1/data_nr/tokenizer/tokenizer.json'; TRAIN=P/'g2b_tokenizer_t50/p1-views-v1/TRAIN.jsonl'
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False)
 # Hash the entire actual input set before deriving or fitting anything.
 files=[]
 for pattern in ('shard1-w*/run/units/*/*/reviewed-v*.json','shard1-w*/run/units/*/*/drafts-v*.json','shard1-redo-notes/run/units/*/*/drafts-v*.json','p2-luna-terra*/units/*/*/drafts-v*.json'):
  files+=glob.glob(str(Q/pattern))
 files=sorted(set(files)); inputs=[str(OLD/'fit.jsonl'),str(OLD/'lockbox.jsonl'),str(TRAIN),str(BIN),str(TOK),*files]
 pins={p:file_sha(Path(p)) for p in inputs}; (OUT/'source-sha256.json').write_text(json.dumps(pins,sort_keys=True,indent=2)+'\n')
 old=[json.loads(l) for l in open(OLD/'fit.jsonl')]; oldhash={x['sha256'] for x in old}; docs={json.loads(l)['sha256'] for l in open(TRAIN)}
 authors={};meta={}
 for p in files:
  try:
   obj=json.load(open(p));d=obj.get('drafts',obj)
   for c in d['candidates']:
    answer='\n'.join(m['content'] for m in c.get('messages',[]) if m['role']=='assistant'); sha=h(answer)
    if sha in oldhash and sha not in docs:
     gen=c.get('generator','unknown');authors.setdefault(sha,gen);meta[sha]=answer
  except (KeyError,TypeError,ValueError):continue
 # Dominant generator capped at 50% of identified factory answer bytes;
 # unknown generator rows are excluded rather than counted as another teacher.
 totals=collections.Counter()
 for k,v in authors.items():
  if v!='unknown':totals[v]+=len(meta[k].encode())
 limit=min(sum(totals.values())//2, sum(totals.values())-max(totals.values(),default=0)); used=collections.Counter(); texts=[]; count=collections.Counter();seen=set()
 for r in old:
  sha=r['sha256'];text=r['text']; assert h(text)==sha
  if sha not in docs:
   a=authors.get(sha,'unknown');n=len(text.encode())
   if a=='unknown' or used[a]+n>limit:continue
   used[a]+=n;count['factory']+=n
  else:count['p1_train']+=len(text.encode())
  if sha not in seen:texts.append(text);seen.add(sha)
 while used and max(used.values()) * 2 > sum(used.values()):
  dominant=max(used,key=used.get)
  for i in range(len(texts)-1,-1,-1):
   sha=h(texts[i])
   if authors.get(sha)==dominant and sha not in docs:
    removed=texts.pop(i); seen.remove(sha); n=len(removed.encode()); used[dominant]-=n; count["factory"]-=n;break
  else:raise RuntimeError("cannot enforce generator cap")
 # Compare stories against selection panel on 13-word text shingles; no
 # validation split used. The source is historically tokenized and lossy risks
 # are checked by UTF-8 roundtrip; known upstream train/val collisions remain.
 import re,unicodedata
 def grams(s):
  w=re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold());return set(zip(*(w[i:] for i in range(13)))) if len(w)>=13 else set()
 box=set()
 for line in open(OLD/'lockbox.jsonl'):
  x=json.loads(line);box.update(grams(x['prompt']));box.update(grams(x['answer']))
 t=Tokenizer.from_file(str(TOK)); assert t.token_to_id('<|endoftext|>')==0
 raw=np.memmap(BIN,dtype='<u2',mode='r'); ends=np.flatnonzero(raw==0); last=0; nstories=0
 for end in ends:
  ids=raw[last:end].tolist();last=int(end)+1
  if len(ids)<30:continue
  text=t.decode(ids,skip_special_tokens=True); sha=h(text)
  if not text or '\ufffd' in text or sha in seen or box & grams(text):continue
  texts.append(text);seen.add(sha);count['tinystories']+=len(text.encode());nstories+=1
  if count['tinystories']>=6_000_000:break
 if count['tinystories']<1_000_000:raise RuntimeError('story pool unexpectedly small')
 corpus=OUT/'fit.jsonl'
 with corpus.open('x') as f:
  for text in texts:f.write(json.dumps({'sha256':h(text),'text':text},ensure_ascii=False)+'\n')
 for path,sha in pins.items():
  if file_sha(Path(path))!=sha:raise ValueError('input changed: '+path)
 (OUT/'NOTE.md').write_text('# Refit inputs\n\nPinned pre-fit inputs: source-sha256.json, SHA-256 '+file_sha(OUT/'source-sha256.json')+'. Previous fit SHA '+pins[str(OLD/'fit.jsonl')]+'. Historical TinyStories train binary SHA '+pins[str(BIN)]+'; tokenizer SHA '+pins[str(TOK)]+'. Source is real TinyStories, historically tokenized, not an admitted weight-training source; upstream train/validation collisions and original acquisition revision caveats are documented in docs/research_notes/2026-10-11_upstream_tinystories_attribution_and_heldout_quarantine.md. Exact 13-word selection-panel overlap is excluded; semantic/family disjointness from future phase manifests is pending.\n\nFit corpus SHA '+file_sha(corpus)+'; text bytes by source '+json.dumps(count,sort_keys=True)+'; factory generator bytes '+json.dumps(used,sort_keys=True)+'; identified factory style cap '+str(limit)+' bytes per generator, unknown excluded. Story documents '+str(nstories)+'. The style cap applies only to identified factory answers, not P1 TRAIN authors or the upstream single-generator TinyStories collection. Exact-SHA deduplication; no internal near-duplicate guarantee.\n')
 print('corpus',dict(count),'authors',dict(used),'stories',nstories,flush=True)
 build_from_iterator(iter(texts),OUT/'bpe-12288',{'fit_sha256':file_sha(corpus),'sources_sha256':file_sha(OUT/'source-sha256.json')},12288)
 print('tokenizer SHA',file_sha(OUT/'bpe-12288/tokenizer.json'),flush=True)
if __name__=='__main__':main()
