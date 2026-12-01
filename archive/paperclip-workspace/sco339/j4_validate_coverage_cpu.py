"""Read-only train-role cache/replay coverage validation. Writes aggregate receipt only."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np

manifest=Path(r'E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json')
replay=Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay')
out=Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_COVERAGE_CPU_V1.json')
if out.exists():raise FileExistsError(out)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
want='f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634'
if sha(manifest)!=want:raise ValueError('manifest mismatch')
m=json.loads(manifest.read_text(encoding='utf-8'))
if m['role']!='train' or m['label']!='UNCLEAN' or (m['B'],m['S'])!=(32,256):raise ValueError('role or shape')
for n in ('x.npy','y.npy'):
 if sha(replay/n)!=m['record_meta']['arrays'][n]['sha256']:raise ValueError('replay hash mismatch')
pin=manifest.parent/m['replay_sha']['path']
if sha(pin)!=m['replay_sha']['sha256']:raise ValueError('micro hash file mismatch')
x=np.load(replay/'x.npy',mmap_mode='r',allow_pickle=False);y=np.load(replay/'y.npy',mmap_mode='r',allow_pickle=False);checks=np.load(pin,mmap_mode='r',allow_pickle=False)
steps=np.zeros(381,dtype=np.int64);micro_counts=np.zeros(6096,dtype=np.int64)
for i in range(6096):
 h=hashlib.sha256(np.ascontiguousarray(x[i],dtype=np.uint16).tobytes()).digest()[:8]
 if h!=bytes(checks[i]):raise ValueError('micro replay hash mismatch at '+str(i))
for shard in m['shards']:
 p=manifest.parent/shard['payload']['path']
 if sha(p)!=shard['payload']['sha256']:raise ValueError('payload hash mismatch')
 with np.load(p,allow_pickle=False) as z:
  micro=z['micro'].astype(np.int64);b=z['b'].astype(np.int64);s=z['s'].astype(np.int64);mass=z['mass']
  eligible=(micro<6096)&(mass>=m['mass_floor'])
  mi=micro[eligible]; bi=b[eligible]; si=s[eligible]
  if np.any(mi<0) or np.any(bi<0) or np.any(bi>=32) or np.any(si<0) or np.any(si>=256):raise ValueError('coordinate error')
  labels=y[mi,bi,si];valid=labels!=65535
  micro_counts+=np.bincount(mi[valid],minlength=6096)[:6096]
steps[:]=micro_counts.reshape(381,16).sum(axis=1)
result={'label':'UNCLEAN','role':'train','manifest_sha256':want,'updates':381,'microbatches':6096,'matched_replay_x_sha_count':6096,'valid_rows':int(steps.sum()),'minimum_valid_rows_per_update':int(steps.min()),'zero_valid_updates':int((steps==0).sum()),'minimum_valid_rows_per_microbatch':int(micro_counts.min()),'zero_valid_microbatches':int((micro_counts==0).sum()),'definition':'mass>=manifest floor and replay target !=65535; trainer-level proof and seed isolation remain','residuals':m['residuals']}
tmp=out.with_suffix('.tmp')
with tmp.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
os.replace(tmp,out)
print(json.dumps({'path':str(out),'sha256':sha(out),'result':result}),flush=True)
