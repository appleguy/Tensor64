"""CPU-only model initialization repeatability and replay-order sanity, UNCLEAN."""
import hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,r'E:\Tensor64\sco165\source_v2')
from experiments.t64_quality.t64cs_hybrid import build_model
torch.set_num_threads(2)
ck=Path(r'E:\Tensor64\runs\lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt')
replay=Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay')
out=Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_SEED_CPU_V1.json')
if out.exists():raise FileExistsError(out)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
if digest(ck)!='260add3a7c158812f3b749bf6402257c4f9f8946ed983a1738216169578c1e89':raise ValueError('checkpoint pin mismatch')
c=torch.load(ck,map_location='cpu',weights_only=True);config=c['arch_config'];del c
def trial(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 m=build_model(config);h=hashlib.sha256()
 for name,t in sorted(m.state_dict().items()):
  h.update(name.encode());h.update(t.detach().contiguous().numpy().tobytes())
 del m
 x=np.load(replay/'x.npy',mmap_mode='r',allow_pickle=False)
 digest=hashlib.sha256(np.ascontiguousarray(x[0],dtype=np.uint16).tobytes()).hexdigest()
 return {'seed':seed,'state_sha256':h.hexdigest(),'first_replay_sha256':digest}
r=[trial(s) for s in (1996,1996,1997,1997)]
if r[0]!=r[1] or r[2]!=r[3] or r[0]['state_sha256']==r[2]['state_sha256'] or len({x['first_replay_sha256'] for x in r})!=1:raise ValueError('seed trial failed')
report={'label':'UNCLEAN','device':'CPU','cuda_initialized':torch.cuda.is_initialized(),'source':'E:\\Tensor64\\sco165\\source_v2','models':r,'limits':'direct build_model trial, not full trainer initialization/optimizer/RNG or all-replay proof','residuals':['178 legacy train and 4 validation hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT disjointness unproven']}
out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'report':report}),flush=True)
