#!/usr/bin/env python3
"""Measured post-startup replay slot and supervised-label throughput."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--progress',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);a=p.parse_args()
 rows=[json.loads(l) for l in a.progress.open() if l.strip()];rows=[r for r in rows if 'elapsed_s' in r and 'tokens_seen' in r and 'step' in r]
 if len(rows)<2:raise ValueError('probe needs at least two timed optimizer records')
 first,last=rows[0],rows[-1];seconds=last['elapsed_s']-first['elapsed_s']
 if seconds<90:raise ValueError('probe timed interval below 90 seconds')
 meta=json.loads((a.replay/'record_meta.json').read_text());acc=meta['grad_accum'];y=np.load(a.replay/'y.npy',mmap_mode='r')
 start,end=first['step']*acc,last['step']*acc
 if not 0<=start<end<=len(y):raise ValueError('probe step range outside replay')
 labels=sum(int(np.count_nonzero(y[i:min(i+256,end)]!=65535)) for i in range(start,end,256));slots=last['tokens_seen']-first['tokens_seen']
 print(json.dumps({'elapsed_s':seconds,'first_step':first['step'],'last_step':last['step'],'slots':slots,'labels':labels,'slots_per_s':slots/seconds,'labels_per_s':labels/seconds,'screen':labels/seconds<55000}))
if __name__=='__main__':main()
