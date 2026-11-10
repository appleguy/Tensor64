#!/usr/bin/env python3
"""Choose a matched document-and-update boundary in the 100–120M screen range."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.g2b_sft_design.g2b_window_replay_binding import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--target',type=int,default=110_000_000);a=p.parse_args()
 arms=['p1-16k','refit-12k'];counts=[];ends=[]
 for arm in arms:
  y=np.load(a.root/arm/'y.npy',mmap_mode='r').reshape(-1,256);c=np.empty(len(y),dtype='u2');e=[]
  for first in range(0,len(y),4096):
   part=np.asarray(y[first:first+4096]);c[first:first+len(part)]=np.count_nonzero(part!=65535,axis=1);e.extend((np.flatnonzero(np.any(part==1,axis=1))+first).tolist())
  counts.append(np.cumsum(c,dtype=np.uint64));ends.append(np.array(e,dtype=np.int64))
 if len(ends[0])!=len(ends[1]):raise ValueError('EOS counts differ')
 doc_end=np.maximum(ends[0],ends[1])+1
 order=[json.loads(l) for l in (a.root/'order.jsonl').open()]
 if len(doc_end)!=len(order) or np.any(doc_end[1:]<=doc_end[:-1]):raise ValueError('document alignment differs')
 candidates=np.flatnonzero((doc_end%512==0)&(counts[0][doc_end-1]>=100_000_000)&(counts[0][doc_end-1]<=120_000_000))
 if not len(candidates):raise ValueError('no whole-document update boundary in screen range')
 index=int(candidates[np.argmin(np.abs(counts[0][doc_end[candidates]-1].astype(np.int64)-a.target))]);last=int(doc_end[index]);root_manifest=json.loads((a.root/'manifest.json').read_text())
 result={'status':'whole-document matched prefix; screen only','steps':last//512,'windows':last,'documents':index+1,'raw_bytes':sum(r[6] for r in order[:index+1]),'labels':{name:int(counts[j][last-1]) for j,name in enumerate(arms)},'full_manifest_sha256':sha(a.root/'manifest.json'),'order_sha256':root_manifest['order_sha256']}
 path=a.root/'screen.json'
 with path.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
