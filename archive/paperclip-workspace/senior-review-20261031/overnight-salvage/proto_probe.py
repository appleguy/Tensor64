#!/usr/bin/env python3
"""Read-only generic protobuf string index, not a provider role decoder.

Never exports raw text. Sampled class/keyword statistics guide exact parser work.
"""
import collections,hashlib,json,pathlib,re,sqlite3
ROOT=pathlib.Path(__file__).resolve().parent
inventory=json.loads((ROOT/'inventory.json').read_text())
dbs=inventory['native_session_candidates']['astra_sqlite']
TOKENS=re.compile(r'\b(tensor64|n64|rsp|rdram|engram|sc64|multi.?position|moe|neural|tok/?s|pi dma)\b',re.I)
def readvar(buf,i):
 v=0
 for k in range(10):
  if i>=len(buf):raise ValueError('short varint')
  b=buf[i];i+=1
  v|=(b&127)<<(7*k)
  if b<128:return v,i
 raise ValueError('long varint')
def parse(buf,depth=0):
 if depth>6:return []
 i=0;output=[];count=0
 while i<len(buf):
  key,i=readvar(buf,i);field=key>>3;wire=key&7
  if field<=0 or field>1024:raise ValueError('invalid field')
  count+=1
  if count>2000:raise ValueError('too many fields')
  if wire==0:_,i=readvar(buf,i)
  elif wire==1:i+=8
  elif wire==5:i+=4
  elif wire==2:
   n,i=readvar(buf,i)
   if n<0 or i+n>len(buf):raise ValueError('invalid length')
   sub=buf[i:i+n];i+=n
   try:
    text=sub.decode('utf8')
    printable=sum(c.isprintable() or c in '\r\n\t' for c in text)/max(1,len(text))
    if len(text)>=28 and printable>0.90 and not ('\x00' in text):
     output.append((depth,field,text))
   except UnicodeError:pass
   if sub and len(sub)<=1_000_000 and depth<6:
    try:output+=parse(sub,depth+1)
    except ValueError:pass
  else:raise ValueError('wire')
  if i>len(buf):raise ValueError('overflow')
 return output
res=[]
for db in dbs:
 path=pathlib.Path(db['path'])
 cx=sqlite3.connect('file:'+str(path)+'?mode=ro&immutable=1',uri=True)
 counts=collections.Counter(); hits=collections.Counter(); fields=collections.Counter()
 for idx,typ,st,blob in cx.execute('SELECT idx,step_type,status,step_payload FROM steps ORDER BY idx'):
  if not blob:continue
  try:ts=parse(blob)
  except ValueError:
   counts['unparsable']+=1;continue
  counts['parsed']+=1
  for dep,field,s in ts:
   fields[(typ,dep,field)]+=1
   if TOKENS.search(s):hits[typ]+=1
   if len(s)>100:counts[f'long_type_{typ}']+=1
 res.append({'conversation':db['conversation_id'],'source_sha256':db['sha256'],
             'steps':sum(1 for _ in cx.execute('select 1 from steps')),
             'parse_counts':dict(counts),
             'keyword_hits_by_step_type':dict(hits),
             'top_field_paths':[{'type':t,'depth':dep,'field':field,'count':n} for (t,dep,field),n in fields.most_common(10)]})
 cx.close()
p=ROOT/'proto_probe_index.json'
with p.open('x') as f:json.dump({'schema':'astra-protobuf-readonly-structure-v1','role_decoded':False,'no_raw_text_exported':True,'conversations':res},f,indent=2)
print(json.dumps({'conversations':len(res),'keywordHitTotal':sum(sum(v['keyword_hits_by_step_type'].values()) for v in res),'sourceBytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':[{'id':v['conversation'][:8],'steps':v['steps'],'hits':v['keyword_hits_by_step_type']} for v in res]},indent=2))
