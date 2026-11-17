import json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
E=Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1')
T=Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
R=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_full_pass62')
NAMES=['loop_eval_questions95.jsonl','fixed95_references.jsonl','panel391.jsonl','blind_screen_128_prompts.jsonl']
tok=Tokenizer.from_file(str(T)); refs=[set() for _ in NAMES]
def fields(row):
 out=[]
 for k in ('question','prompt','answer','neutral_reference','ultra_reference','source_passage','reference'):
  v=row.get(k)
  if isinstance(v,str) and v.strip():out.append((k,v))
 q=row.get('question') or row.get('prompt');a=row.get('answer') or row.get('neutral_reference') or row.get('ultra_reference')
 if q and a:out.append(('question+answer',q+' '+a))
 return out
for i,n in enumerate(NAMES):
 with (E/n).open() as f:
  for line in f:
   for field,s in fields(json.loads(line)):
    ids=tok.encode(s,add_special_tokens=False).ids
    refs[i].update(tuple(ids[j:j+13]) for j in range(max(0,len(ids)-12)))
rows=[];all_shingles=set();total=0;doc_hits=[];dup=0;seen=set()
for txt in sorted(R.glob('*.txt')):
 s=txt.read_text(errors='replace'); ids=tok.encode(s,add_special_tokens=False).ids; total+=len(ids)
 sig=hashlib.sha256(s.encode()).hexdigest()
 if sig in seen:dup+=1
 seen.add(sig)
 shingles=[tuple(ids[j:j+13]) for j in range(max(0,len(ids)-12))];all_shingles.update(shingles)
 fields_hit=[]
 for i,n in enumerate(NAMES):
  if any(g in refs[i] for g in shingles):fields_hit.append(n)
 if fields_hit:doc_hits.append({'doc':txt.stem,'char_count':len(s),'token_count':len(ids),'eval_files':fields_hit})
print(json.dumps({'tokenizer_sha256':hashlib.sha256(T.read_bytes()).hexdigest(),'method':'exact contiguous D640 13-token shingle; each issue PDF-to-text is a doc; matches against all question/prompt/answer/reference/source_passage fields and question+answer pair in sealed target eval fixtures','fixture_sha256':{n:hashlib.sha256((E/n).read_bytes()).hexdigest() for n in NAMES},'doc_count':len(list(R.glob('*.txt'))),'tokens':total,'unique_13grams':len(all_shingles),'exact_text_duplicates':dup,'ref_13gram_counts':[len(x) for x in refs],'match_doc_count':len(doc_hits),'match_docs':doc_hits},indent=2))
