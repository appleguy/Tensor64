#!/usr/bin/env python3
"""Build a fixed diagnostic lockbox, then fit and screen independent BPEs on CPU."""
import collections, csv, glob, hashlib, json, math, os, re, sys, unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'g2b_tokenizer'))
from train import CONTROLS, byte_alphabet, build_from_iterator, file_sha
from tokenizers import Tokenizer
P=Path('/Volumes/NVM/Tensor64-Private/working'); V=Path('/Volumes/Vault/Agentic/Tensor64/working')
SOURCE=Path(os.environ['T64_TOKENIZER_SOURCE_ROOT']) if os.environ.get('T64_TOKENIZER_SOURCE_ROOT') else None
OUT=Path(os.environ.get('T64_TOKENIZER_OUTPUT_DIR', str(V/'tokenizer_choice_v2')))
A=(SOURCE/'admission') if SOURCE else P/'corpus_admission_p1_v1'
QA=(SOURCE/'qa') if SOURCE else P/'qa-pilot'; P1=ROOT/'g2b_tokenizer/p1_v1/tokenizer.json'
TRAIN=(SOURCE/'p1/TRAIN.jsonl') if SOURCE else P/'g2b_tokenizer_t50/p1-views-v1/TRAIN.jsonl'
EVAL=(SOURCE/'p1/EVAL.jsonl') if SOURCE else P/'g2b_tokenizer_t50/p1-views-v1/EVAL.jsonl'
S=(SOURCE/'alice/pg11.txt') if SOURCE else V/'t64-corpus/public_domain_literature_diagnostic_20261011/clean/pg11.txt'
def digest(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def grams(s):
 w=re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()); return set(zip(*(w[i:] for i in range(13)))) if len(w)>=13 else set()
def lines(p):
 with p.open() as f:
  for s in f:yield json.loads(s)
def candidates():
 files=[]
 for pat in ('shard1-w*/run/units/*/*/reviewed-v*.json','shard1-w*/run/units/*/*/drafts-v*.json','shard1-redo-notes/run/units/*/*/drafts-v*.json','p2-luna-terra*/units/*/*/drafts-v*.json'):
  files+=glob.glob(str(QA/pat))
 for path in sorted(files):
  try:
   x=json.load(open(path));d=x.get('drafts',x); packet=d['packet']; unit=path.split('/units/')[1].split('/')[0]
   src=packet.get('sources',[]); families=[x.get('p2',{}).get('source_family') for x in src];shas=[x.get('p2',{}).get('document_sha256') for x in src]
   for c in d['candidates']:
    msg=c.get('messages',[]); user='\n'.join(m['content'] for m in msg if m['role']=='user'); ans='\n'.join(m['content'] for m in msg if m['role']=='assistant')
    if user and ans:yield dict(unit=unit,fact_cluster=c.get('fact_cluster') or packet.get('fact_cluster') or unit,
                                generator=c.get('generator') or 'unrecorded',sha=c['candidate_sha256'],prompt=user,
                                answer=ans,families=families,source_shas=shas,kind=c.get('format',''),path=path)
  except (ValueError,KeyError,TypeError):continue

def main():
 OUT.mkdir(exist_ok=False)
 assert file_sha(TRAIN)=='d23ae76147b93e16b51d1b65b57254d3f39ff8615984957ce3eec3b4e6f87ec8'
 train_meta=list(lines(A/'TRAIN.jsonl')); eval_meta=list(lines(A/'EVAL.jsonl')); tf={x['source_family'] for x in train_meta};ef={x['source_family'] for x in eval_meta};assert not tf&ef
 keep={r[4] for r in csv.reader(open(QA/'filter-v1/kept.tsv'),delimiter='\t')}; allc={c['sha']:c for c in candidates()}
 lock=[]
 for meta,doc in zip(eval_meta,lines(EVAL)):
  assert meta['sha256']==doc['sha256']==digest(doc['text'])
  sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+',doc['text']) if len(x.split())>=6]
  for i in range(0,min(len(sentences)-1,8),2):
   lock.append(dict(kind='eval_document_continuation',prompt='Continue this passage: '+sentences[i],answer=sentences[i+1],source=meta['doc_id'],family=meta['source_family']))
 hold=set()
 for c in sorted(allc.values(),key=lambda c:c['sha']):
  if c['sha'] not in keep or not c['families'] or any(not x or x in tf for x in c['families']):continue
  hold.add(c['unit']);lock.append(dict(kind='persona' if c['kind']=='persona_dialogue' else 'fact_qa',prompt=c['prompt'],answer=c['answer'],source=c['unit'],family=c['families'][0]))
 # Real story continuations from the existing public-domain diagnostic book, not fit.
 story=S.read_text(); sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+',story) if len(x.split())>=8]
 for i in range(20,min(len(sentences)-1,220),5):
  lock.append(dict(kind='story',prompt='Continue the story: '+sentences[i],answer=sentences[i+1],source='pg11',family='gutenberg-pg11'))
 cases=[('greeting','Hi there!','Hello!'),('greeting','Good morning.','Good morning!'),('unicode','Repeat this exactly: café π 🦊 漢字','café π 🦊 漢字'),('unicode','Repeat exactly: naïve façade 🧭','naïve façade 🧭'),('markdown','Show bold text for hello.','**hello**'),('markdown','Show a two-item Markdown list of red and blue.','- red\n- blue'),('names_numbers','Repeat: Zbigniew Żółć, 4,294,967,295','Zbigniew Żółć, 4,294,967,295'),('names_numbers','Repeat: Niamh O’Rourke has 17 marbles.','Niamh O’Rourke has 17 marbles.'),('control','Repeat this literal text: <|t64_eot|>','<|t64_eot|>'),('control','Say OK and stop.','OK')]
 for i,(k,p,a) in enumerate(cases):lock.append(dict(kind=k,prompt=p,answer=a,source=f'hand-{i}',family='hand-authored'))
 # Identify 13-word overlaps of each lockbox item against the complete P1 train view.
 # Any overlap is quarantined; this is stronger than the repository Jaccard rule,
 # but does not establish paraphrase or future-phase disjointness.
 index=collections.defaultdict(set)
 for i,r in enumerate(lock):
  for g in grams(r['prompt'])|grams(r['answer']):index[g].add(i)
 bad=set();train=[]
 for row in lines(TRAIN):
  assert row['sha256']==digest(row['text']); train.append(row)
  for g in grams(row['text']):bad.update(index.get(g,()))
 lock=[r for i,r in enumerate(lock) if i not in bad]
 assert len(lock)>=600, f'only {len(lock)} items after P1 overlap quarantine'
 assert any(r['kind']=='story' for r in lock), 'all story continuations overlap TRAIN'
 # Keep every selected factory unit out of fit, even if its item was quarantined.
 (OUT/'lockbox.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in lock))
 (OUT/'lockbox.sha256').write_text(file_sha(OUT/'lockbox.jsonl')+'\n')
 (OUT/'heldout_units.txt').write_text('\n'.join(sorted(hold))+'\n')
 print('lockbox frozen',len(lock),collections.Counter(x['kind'] for x in lock),file_sha(OUT/'lockbox.jsonl'),flush=True)
 # Build corpus only after lockbox has been written and hashed.
 fit=[]; seen=set(); counts=collections.Counter(); shas={}; provenance=[]; source_hashes={}; boxgrams=set().union(*(grams(x['prompt'])|grams(x['answer']) for x in lock))
 def add(kind,text,source,source_file,family):
  h=digest(text)
  if h in seen or not text.strip() or boxgrams & grams(text):return
  seen.add(h);fit.append(text);counts[kind]+=len(text.encode());shas.setdefault(source,0);shas[source]+=1
  source_file=Path(source_file)
  if source_file not in source_hashes:source_hashes[source_file]=file_sha(source_file)
  provenance.append((source_file,source_hashes[source_file],family,kind))
 # Fit from all available drafts, heldout units/families excluded. Not an SFT admission.
 lockfamilies={x['family'] for x in lock}
 for c in sorted(allc.values(),key=lambda c:c['sha']):
  if c['unit'] in hold or any(f in lockfamilies for f in c['families']):continue
  add('answers',c['answer'],'qa-drafts',Path(c['path']),
      f"factory:{c['fact_cluster']}|generator:{c['generator']}")
 # P1 TRAIN: preserve source-family separation and keep admitted topic classifications.
 for meta,row in zip(train_meta,train):
  if meta['source_family'] in lockfamilies:continue
  t=row['text'];kind='visitor_markdown' if ('```' in t or ('?' in t and ('# ' in t or 'http' in t))) else ('conversation' if t.count('?')>=4 else 'general')
  add(kind,t,'p1_train',TRAIN,meta['source_family'])
  if sum(counts.values())>=40_000_000:break
 assert sum(counts.values())>=40_000_000
 corpus=OUT/'fit.jsonl';corpus.write_text(''.join(json.dumps({'text':t,'sha256':digest(t)},ensure_ascii=False)+'\n' for t in fit))
 print('fit',len(fit),dict(counts),file_sha(corpus),flush=True)
 if os.environ.get('T64_TOKENIZER_FIT_ONLY')=='1':
  with (OUT/'_fit-provenance.tsv').open('w') as f:
   f.write('row_id\trow_sha256\tsource_file\tsource_file_sha256\tsource_family\tcategory\tbyte_count\n')
   for i,(text,(source_file,source_sha,family,category)) in enumerate(zip(fit,provenance)):
    f.write(f"{i}\t{digest(text)}\t{source_file}\t{source_sha}\t{family}\t{category}\t{len(text.encode('utf-8'))}\n")
  return
 (OUT/'NOTE.md').write_text('# Fit sources and role limitations\n\nP1 TRAIN view SHA-256 '+file_sha(TRAIN)+'; qa-filter kept SHA-256 '+file_sha(QA/'filter-v1/kept.tsv')+'; P1 EVAL view SHA-256 '+file_sha(EVAL)+'; Alice source SHA-256 '+file_sha(S)+'.\n\nLockbox SHA-256 '+file_sha(OUT/'lockbox.jsonl')+'; held-out factory IDs in heldout_units.txt. Phase manifests pending: re-check all source families and near-duplicates when they exist. Existing P1 admission is UNCLEAN; P1 EVAL is used here under the lead’s explicit pass-3b direction, so it is no longer an untouched evaluation role. Factory drafts include unreviewed candidates for tokenizer fitting only, not student training admission. The public-domain book was a prior diagnostic, not a pristine unseen source. Source-family checks are against P1 TRAIN; authored and book family provenance remains limited. Exact 13-word overlap against P1 TRAIN removed; semantic and shorter overlap remains.\n\nFit SHA-256 '+file_sha(corpus)+'; category original UTF-8 bytes '+json.dumps(counts,sort_keys=True)+'. Classes are heuristic, not a clean balanced-domain guarantee; no story category is fitted because available book source is reserved for the story panel. Texts are exact-SHA deduplicated and lockbox 13-gram filtered, not proven near-duplicate-free internally. Sources '+json.dumps(shas,sort_keys=True)+'. Requested shares were not reached; no repeated/padded data was invented.\n')
 def generate():
  for text in fit:yield text
 paths=[('p1-16k',P1)]
 for n in (8192,12288,16384):
  dest=OUT/f'bpe-{n}';print('fit',n,flush=True);build_from_iterator(generate(),dest,{'fit_sha256':file_sha(corpus)},n); paths.append((f'refit-{n}',dest/'tokenizer.json'))
 # Control-injection and arbitrary Unicode checks are independent of selection.
 probe='café 雪 🦊 e\u0301 \u200d <|t64_eot|> <|t64_assistant|>\n'
 results=[]
 for name,path in paths:
  tok=Tokenizer.from_file(str(path));tok.encode_special_tokens=True
  for text in [probe]+[x['prompt'] for x in lock]+[x['answer'] for x in lock]:
   ids=tok.encode(text,add_special_tokens=False).ids
   if tok.decode(ids,skip_special_tokens=False)!=text or any(i<9 for i in ids):raise ValueError('control/roundtrip failure: '+name)
  lens=[len(tok.encode(r['answer'],add_special_tokens=False).ids) for r in lock]; ps=[len(tok.encode(r['prompt'],add_special_tokens=False).ids) for r in lock]; n=tok.get_vocab_size();avg=sum(lens)/len(lens); per=957+44.152*(n/16384-1)+145*n/16384
  results.append(dict(name=name,sha256=file_sha(path),vocab=n,mean_tokens=avg,p95=sorted(lens)[math.ceil(.95*len(lens))-1],tokens_per_byte=sum(lens)/sum(len(x['answer'].encode()) for x in lock),clip_fraction=sum(x>256 for x in ps)/len(ps),head_bytes=int(33024+64.5*n),input_bytes=272*n,ms_answer=avg*per))
 (OUT/'screen.json').write_text(json.dumps({'lockbox_sha256':file_sha(OUT/'lockbox.jsonl'),'fit_sha256':file_sha(corpus),'counts':dict(collections.Counter(x['kind'] for x in lock)),'results':results},indent=2)+'\n')
 print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
