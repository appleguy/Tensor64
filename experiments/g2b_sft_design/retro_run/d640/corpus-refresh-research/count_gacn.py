import json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
p=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/gacn-gps/bundle/gacn-full.jsonld')
d=json.loads(p.read_text()); t=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
def clean(x):
 if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if k not in ('schema:image','contentUrl')}
 if isinstance(x,list): return [clean(v) for v in x]
 return x
for mode in ('all','games','print'):
 rows=[]
 for r in d['@graph']:
  typ=r.get('@type',[]); typ=[typ] if isinstance(typ,str) else typ
  game=any(x in ('schema:VideoGame','class:GamePackage') for x in typ)
  if mode=='games' and not game or mode=='print' and game: continue
  rows.append(json.dumps(clean(r),ensure_ascii=False,sort_keys=True,separators=(',',':')))
 h=[hashlib.sha256(s.encode()).digest() for s in rows]
 uniq=list(dict.fromkeys(rows))
 counts=[len(t.encode(s).ids) for s in rows]
 ucounts=[len(t.encode(s).ids) for s in uniq]
 print(mode,'rows',len(rows),'unique',len(uniq),'duplicates',len(rows)-len(uniq),'token_sum',sum(counts),'unique_token_sum',sum(ucounts),'max',max(ucounts),'sha_concat',hashlib.sha256(''.join(hh.hex() for hh in h).encode()).hexdigest())
