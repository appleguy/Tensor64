#!/usr/bin/env python3
"""Matched-prompt bootstrap of 12K-minus-16K answer BPB for both seeds."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np


def compare(docs, replicates=10000):
 if len(docs) != 4 or any(d.get('diagnostic_partial') is not False for d in docs):
  raise ValueError('need four complete scores')
 def digest(value):
  return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None
 if any(not digest(d.get('panel_sha256')) or not digest(d.get('checkpoint_sha256')) or not digest(d.get('tokenizer_sha256')) for d in docs):
  raise ValueError('missing or invalid source hashes')
 if len({d['panel_sha256'] for d in docs}) != 1:
  raise ValueError('mismatched lockbox')
 if len({d['checkpoint_sha256'] for d in docs}) != 4:
  raise ValueError('duplicate checkpoints')
 if docs[0]['tokenizer_sha256'] != docs[1]['tokenizer_sha256'] or docs[2]['tokenizer_sha256'] != docs[3]['tokenizer_sha256']:
  raise ValueError('tokenizer mismatch within arm')
 records = [d['per_prompt'] for d in docs]
 if not records[0] or any(d.get('rows') != len(r) for d, r in zip(docs, records)):
  raise ValueError('empty or inconsistent row count')
 for rows in records:
  if len(rows) != len(records[0]):
   raise ValueError('paired row count differs')
  for index, row in enumerate(rows):
   if type(row.get('index')) is not int or row['index'] != index:
    raise ValueError('missing, duplicate or reordered prompt index')
   if type(row.get('bytes')) is not int or row['bytes'] <= 0:
    raise ValueError('invalid answer byte count')
   if type(row.get('nll_nats')) not in (int, float) or not math.isfinite(row['nll_nats']) or row['nll_nats'] < 0:
    raise ValueError('invalid answer NLL')
   if type(row.get('prompt_clipped')) is not bool:
    raise ValueError('missing or invalid prompt clipping flag')
 sizes = [[r['bytes'] for r in rows] for rows in records]
 if any(s != sizes[0] for s in sizes):
  raise ValueError('paired answer bytes differ')
 if type(replicates) is not int or replicates <= 0:
  raise ValueError('replicates must be positive')
 b=np.array(sizes[0]); nll=np.array([[r['nll_nats'] for r in rows] for rows in records]); deltas=nll[2:4]-nll[:2]
 observed=deltas.sum(axis=1)/(math.log(2)*b.sum()); rng=np.random.default_rng(1996); bootstrap=np.empty(replicates)
 for i in range(replicates):
  ix=rng.integers(len(b),size=len(b)); bootstrap[i]=deltas[:,ix].sum()/(2*math.log(2)*b[ix].sum())
 clipped = [[row['prompt_clipped'] for row in rows] for rows in records]
 return {'seed_1996_12k_minus_16k_bpb':float(observed[0]),'seed_1997_12k_minus_16k_bpb':float(observed[1]),'paired_prompt_bootstrap_95pct':np.quantile(bootstrap,[.025,.975]).tolist(),'replicates':replicates,'bootstrap_seed':1996,
         'prompt_clipping': {'counts_by_input': [sum(flags) for flags in clipped],
                             'paired_seed_mismatch_counts': [sum(a != b for a, b in zip(clipped[i], clipped[i+2])) for i in range(2)],
                             'note': 'Equal clipping flags do not establish equal visible prompt text across tokenizers.'},
         'uncertainty_note':'Prompt bootstrap conditional on these two training seeds; does not quantify training-seed or prompt-population independence.'}


def main():
 p=argparse.ArgumentParser()
 for flag in ('p1-1996','p1-1997','t12-1996','t12-1997'): p.add_argument('--'+flag,type=Path,required=True)
 a=p.parse_args(); docs=[json.loads(x.read_text()) for x in (a.p1_1996,a.p1_1997,a.t12_1996,a.t12_1997)]
 print(json.dumps(compare(docs),indent=2))


if __name__=='__main__': main()
