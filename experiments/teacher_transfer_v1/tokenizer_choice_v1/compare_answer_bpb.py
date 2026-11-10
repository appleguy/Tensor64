#!/usr/bin/env python3
"""Matched-prompt bootstrap of 12K-minus-16K answer BPB for both seeds."""
import argparse,json,math
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser()
 for flag in ('p1-1996','p1-1997','t12-1996','t12-1997'):p.add_argument('--'+flag,type=Path,required=True)
 a=p.parse_args(); docs=[json.loads(x.read_text()) for x in (a.p1_1996,a.p1_1997,a.t12_1996,a.t12_1997)]
 if any(d['diagnostic_partial'] for d in docs) or len({d['panel_sha256'] for d in docs})!=1:raise ValueError('partial or mismatched lockbox')
 sizes=[[r['bytes'] for r in d['per_prompt']] for d in docs]
 if any(s!=sizes[0] for s in sizes) or not sizes[0]:raise ValueError('paired answer bytes differ')
 b=np.array(sizes[0]);nll=np.array([[r['nll_nats'] for r in d['per_prompt']] for d in docs]); deltas=nll[2:4]-nll[:2]
 observed=deltas.sum(axis=1)/(math.log(2)*b.sum());rng=np.random.default_rng(1996);bootstrap=np.empty(10000)
 for i in range(len(bootstrap)):
  ix=rng.integers(len(b),size=len(b));bootstrap[i]=deltas[:,ix].sum()/(2*math.log(2)*b[ix].sum())
 print(json.dumps({'seed_1996_12k_minus_16k_bpb':float(observed[0]),'seed_1997_12k_minus_16k_bpb':float(observed[1]),'paired_prompt_bootstrap_95pct':np.quantile(bootstrap,[.025,.975]).tolist(),'replicates':len(bootstrap),'bootstrap_seed':1996},indent=2))
if __name__=='__main__':main()
