import json
from pathlib import Path
from tokenizers import Tokenizer
p=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/gacn-gps/bundle/gacn-full.jsonld');d=json.loads(p.read_text());t=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
keys=['schema:name','rdfs:label','schema:brand','schema:publisher','schema:datePublished','schema:gamePlatform','schema:price','schema:priceCurrency','schema:inLanguage','schema:locationCreated','schema:materialExtent','gps:warrantedHardware','gps:mediaFormat','ma:mediaFormat','schema:additionalType']
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in ('schema:image','contentUrl','@id','@type')}
 if isinstance(x,list):return [clean(v) for v in x]
 return x
for typ_name, predicate in [('game',lambda r:'schema:VideoGame' in r.get('@type',[])),('print',lambda r:'schema:VideoGame' not in r.get('@type',[]))]:
 rows=[{k:clean(r[k]) for k in keys if k in r} for r in d['@graph'] if predicate(r)]
 print(typ_name, len(rows),sum(len(t.encode(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))).ids) for r in rows))
