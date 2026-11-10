#!/usr/bin/env python3
"""Build paired role-masked CE replays from immutable filter-v1 kept turns."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.g2b_sft_design.templates import load_tokenizer, chat
from experiments.g2b_sft_design.g2b_window_replay_binding import create,sha
from experiments.t64_quality.kd_loss_v1 import micro_sha
B,S,ACC=16,256,32

def pack(x,y):
 n=len(y);k=(n+S-1)//S; X=np.full((k,S),3,dtype='<u2');Y=np.full((k,S),65535,dtype='<u2');L=np.full((k,2),3,dtype='<u2');C=np.zeros(k,dtype='<u2')
 for i in range(k):
  start=i*S;end=min(n,start+S);X[i,:end-start]=x[start:end];Y[i,:end-start]=[v if v>=0 else 65535 for v in y[start:end]];C[i]=end-start
  if start:L[i,2-min(start,2):]=x[start-min(start,2):start]
 return X,Y,L,C

def main():
 p=argparse.ArgumentParser()
 for name in ('kept','p1','t12','arch','out'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--seed',type=int,choices=(1996,1997),required=True);p.add_argument('--positions',type=int,default=5_000_000);a=p.parse_args()
 rows=[json.loads(l) for l in a.kept.open(encoding='utf8')]; assert len(rows)==2133
 expected='f3d14657583c5ca6028a4629a0854b9c9fa306634bc59b7fc55e5756cc6b1491'
 if sha(a.kept)!=expected:raise ValueError('kept set changed')
 toks=[load_tokenizer(a.p1),load_tokenizer(a.t12)];records=[]
 for r in rows:
  turns=[(m['role'],m['content']) for m in r['messages']]; data=[]
  for t in toks:
   x,y=chat(t,turns)
   if y[-1]!=1:raise ValueError('missing explicit EOS')
   data.append((pack(x,y),len(y),sum(v>=0 for v in y)))
  records.append((data,sum(len(m['content'].encode('utf8')) for m in r['messages'])))
 a.out.mkdir(parents=True,exist_ok=False); arch12=json.loads(a.arch.read_text());arch12['vocab_size']=12288
 arch12path=a.out/'architecture-12k.json';arch12path.write_text(json.dumps(arch12,indent=2)+'\n')
 roots=[a.out/'p1-16k',a.out/'refit-12k'];streams=[]
 for root in roots:
  root.mkdir(); streams.append([open(root/(n+'.raw'),'xb',buffering=4<<20) for n in ('x','y','left','y_len')])
 rng=np.random.default_rng(a.seed);windows=[0,0];positions=[0,0];labels=[0,0];size=docs=0;pending=[[],[]]
 with (a.out/'order.jsonl').open('x') as order:
  while True:
   for index in rng.permutation(len(records)):
    index=int(index);data,byte_count=records[index];aligned=max(len(data[0][0][0]),len(data[1][0][0]))
    for arm,(arrs,n,lab) in enumerate(data):
     count=len(arrs[0]);slots=np.floor(np.arange(count)*aligned/count).astype(int)
     dst=[np.full(shape,fill,dtype='<u2') for shape,fill in zip(((aligned,S),(aligned,S),(aligned,2),(aligned,)),(3,65535,3,0))]
     for d,s in zip(dst,arrs):d[slots]=s
     pending[arm].extend(np.any(dst[1]!=65535,axis=1).tolist())
     while len(pending[arm])>=B:
      if not any(pending[arm][:B]):raise ValueError('all-masked CE microbatch')
      del pending[arm][:B]
     for f,d in zip(streams[arm],dst):f.write(d.tobytes())
     windows[arm]+=aligned;positions[arm]+=n;labels[arm]+=lab
    size+=byte_count;docs+=1;order.write(json.dumps([index,rows[index]['candidate_sha256']],separators=(',',':'))+'\n')
    if positions[0]>=a.positions and windows[0]%(B*ACC)==0:break
   else:continue
   break
 for fs in streams:
  for f in fs:f.close()
 for arm,root in enumerate(roots):
  n=windows[arm];micro=n//B
  for name,shape in {'x':(n,S),'y':(n,S),'left':(n,2),'y_len':(n,)}.items():
   src=np.memmap(root/(name+'.raw'),mode='r',dtype='<u2',shape=shape)
   dest=np.lib.format.open_memmap(root/(name+'.npy'),mode='w+',dtype='<u2',shape=(micro,B,*shape[1:]));dest[:]=src.reshape(dest.shape);dest.flush()
  x=np.load(root/'x.npy',mmap_mode='r');np.save(root/'sha.npy',np.stack([np.frombuffer(micro_sha(row),dtype='u1') for row in x]));np.savez(root/'val.npz')
  meta={'n_micro':micro,'B':B,'S':S,'grad_accum':ACC,'steps':micro//ACC,'seed':a.seed,'kept_sha256':expected,'order_sha256':sha(a.out/'order.jsonl'),'documents':docs,'raw_bytes':size,'input_positions':positions[arm],'labels':labels[arm],'warning':'repeated kept records; no validation data'}
  (root/'record_meta.json').write_text(json.dumps(meta,indent=2)+'\n');meta['replay_manifest_sha256']=create(root,a.p1 if arm==0 else a.t12,a.arch if arm==0 else arch12path);(root/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
 (a.out/'manifest.json').write_text(json.dumps({'seed':a.seed,'arms':{r.name:json.loads((r/'summary.json').read_text()) for r in roots}},indent=2)+'\n')
 print(json.dumps({'seed':a.seed,'docs':docs,'bytes':size,'positions':positions,'labels':labels,'windows':windows}),flush=True)
if __name__=='__main__':main()
