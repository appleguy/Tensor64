"""UNCLEAN aggregate train-role replay EOS and exact row duplication audit."""
import hashlib, json
from pathlib import Path
import numpy as np

root=Path(r'E:\Tensor64\cache\sco139')
manifest=root/'lightning16k_seed1996_snapshot_v1.json'
replay=Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay')
out=Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_TRAIN_EOS_AUDIT_V1.json')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
want='f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634'
if out.exists() or sha(manifest)!=want:raise ValueError('existing output or manifest mismatch')
m=json.loads(manifest.read_text(encoding='utf-8'))
if m['role']!='train' or m['label']!='UNCLEAN' or (m['B'],m['S'])!=(32,256):raise ValueError('invalid role or shape')
for name in ('x.npy','y.npy'):
 if sha(replay/name)!=m['record_meta']['arrays'][name]['sha256']:raise ValueError('array hash mismatch')
x=np.load(replay/'x.npy',mmap_mode='r',allow_pickle=False)
y=np.load(replay/'y.npy',mmap_mode='r',allow_pickle=False)
if x.shape[0]<6096 or y.shape[0]<6096 or x.shape[1:]!=(32,256) or y.shape[1:]!=(32,256):raise ValueError('shape mismatch')
eos=valid=0; seen=set(); duplicate=0; rows_with_eos=0
for i in range(6096):
 labels=np.asarray(y[i]); valid+=int(np.count_nonzero(labels!=65535)); eos+=int(np.count_nonzero(labels==0)); rows_with_eos+=int(np.count_nonzero(np.any(labels==0,axis=1)))
 for row in x[i]:
  digest=hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()
  if digest in seen:duplicate+=1
  else:seen.add(digest)
result={'label':'UNCLEAN','role':'train','manifest_sha256':want,'scope':'first 6096 replay microbatches, EOS token 0; exact repeated x rows only, not semantic duplicates or document-level exposure','microbatches':6096,'rows':6096*32,'valid_targets':valid,'eos_targets':eos,'rows_with_eos':rows_with_eos,'duplicate_x_rows':duplicate,'unique_x_rows':len(seen),'residuals':m['residuals']}
with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'result':result}),flush=True)
