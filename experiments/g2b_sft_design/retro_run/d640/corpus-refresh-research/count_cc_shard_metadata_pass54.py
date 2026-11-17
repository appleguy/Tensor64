import io,urllib.request
import pyarrow as pa
import pyarrow.parquet as pq
URL='https://huggingface.co/datasets/PleIAs/common_corpus/resolve/307910e4c5d040d6f318e6edf2a2b97849155771/common_corpus_1/subset_1_1.parquet'
class Ranged(io.RawIOBase):
 def __init__(self,url,size): self.url=url;self.size=size;self.pos=0;self.bytes=0;self.reqs=0
 def readable(self): return True
 def seekable(self): return True
 def tell(self): return self.pos
 def seek(self,offset,whence=0):
  self.pos=(offset if whence==0 else self.pos+offset if whence==1 else self.size+offset);return self.pos
 def read(self,n=-1):
  if n is None or n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}','User-Agent':'Tensor64 corpus audit'})
  with urllib.request.urlopen(req,timeout=40) as r:
   data=r.read()
   if r.status!=206: raise IOError(f'expected 206, got {r.status}; range={self.pos}:{self.pos+n}')
  self.bytes+=len(data);self.reqs+=1;self.pos+=len(data);return data
 def readinto(self,b):
  data=self.read(len(b)); b[:len(data)]=data;return len(data)
# Resolve size by HEAD, without downloading body.
req=urllib.request.Request(URL,method='HEAD')
with urllib.request.urlopen(req,timeout=30) as h: size=int(h.headers['Content-Length'])
f=Ranged(URL,size)
p=pq.ParquetFile(pa.PythonFile(f,mode='r'))
print('file_size',size,'rows',p.metadata.num_rows,'row_groups',p.metadata.num_row_groups,'columns',p.schema.names)
from collections import Counter
counts=Counter(); token_sums=Counter(); lic=Counter(); lic_lang=Counter(); lic_lang_rows=Counter(); n=0; missing=0
for b in p.iter_batches(columns=['language','open_type','license','token_count'],batch_size=20000):
 d=b.to_pydict(); n+=b.num_rows
 for lang,typ,l,t in zip(d['language'],d['open_type'],d['license'],d['token_count']):
  counts[(lang,typ)]+=1;lic[l]+=1;lic_lang[(lang,l)]+=t or 0;lic_lang_rows[(lang,l)]+=1
  if t is None:missing+=1
  else:token_sums[(lang,typ)]+=t
print('rows_read',n,'missing_token_count',missing)
print('remote_bytes',f.bytes,'range_requests',f.reqs)
print('top language/type rows/tokens',[(k,v,token_sums[k]) for k,v in counts.most_common(15)])
print('top licenses',lic.most_common(12))
print('total reported tokenizer tokens',sum(token_sums.values()))
print('English reported tokenizer tokens',sum(v for (lang,typ),v in token_sums.items() if lang=='English'))
eng=sorted(((k[1],v) for k,v in lic_lang.items() if k[0]=='English'),key=lambda x:-x[1]); print('English license rows/tokens',[(k,lic_lang_rows[('English',k)],v) for k,v in eng]); print('strict exact PD+CC0 tokens',sum(v for k,v in eng if k in ('Public Domain','CC0')))
