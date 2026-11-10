#!/usr/bin/env python3
"""Score independently blinded, already-unblinded paired correctness ratings."""
import argparse,json
from pathlib import Path
import numpy as np

def rows(path):
 with path.open(encoding='utf8') as f:
  return [json.loads(line) for line in f if line.strip()]

def score(panel,ratings,replicates=10000):
 ids=[r['id'] for r in panel]
 if len(ids)<600 or len(ids)!=len(set(ids)) or any(not isinstance(i,str) or not i for i in ids):raise ValueError('panel needs >=600 unique string ids')
 known=set(ids);data={}
 for r in ratings:
  key=(r['model_seed'],r['arm'],r['prompt_id']);result=r['correct']
  if key[0] not in (1996,1997) or key[1] not in ('12k','16k') or key[2] not in known or type(result) is not bool or key in data:raise ValueError('invalid, duplicate, or unpaired rating')
  data[key]=int(result)
 if len(data)!=len(ids)*4:raise ValueError('missing prompt/seed/arm ratings')
 diffs=np.array([[data[(seed,'12k',i)]-data[(seed,'16k',i)] for i in ids] for seed in (1996,1997)],dtype=np.float64)
 rng=np.random.default_rng(1996); boots=np.empty(replicates)
 for i in range(replicates):boots[i]=diffs[:,rng.integers(len(ids),size=len(ids))].mean()
 return {'n_prompts':len(ids),'correctness_12k_minus_16k':{str(seed):float(diffs[n].mean()) for n,seed in enumerate((1996,1997))},'pooled_difference':float(diffs.mean()),'paired_prompt_bootstrap_95pct':np.quantile(boots,[.025,.975]).tolist(),'replicates':replicates,'bootstrap_seed':1996}

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',required=True,type=Path);p.add_argument('--ratings',required=True,type=Path);a=p.parse_args()
 print(json.dumps(score(rows(a.panel),rows(a.ratings)),indent=2))
if __name__=='__main__':main()
