#!/usr/bin/env python3
"""Compare complete answer-BPB scores for the long paired E3 runs."""
import argparse
import json
import math
from pathlib import Path
import statistics

PANEL_SHA='5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'

def compare(docs):
    expected={(kind,seed,arm) for kind,seed in [('seqkd',1996),('seqkd',1997),('seqkd',1998),('ce',1996)] for arm in ('p16','c16')}
    if set(docs)!=expected: raise ValueError('missing or unexpected scores')
    counts=None; values={}
    for key, doc in docs.items():
        rows=doc['per_prompt']
        if doc.get('diagnostic_partial') is not False or doc.get('panel_sha256')!=PANEL_SHA or doc.get('rows')!=391 or len(rows)!=391: raise ValueError('panel mismatch or partial score')
        if [x.get('index') for x in rows]!=list(range(391)): raise ValueError('panel ordering mismatch')
        sizes=[x['bytes'] for x in rows]
        if counts is None: counts=sizes
        if sizes!=counts or not all(type(x) is int and x>0 for x in sizes): raise ValueError('answer bytes mismatch')
        nll=[x['nll_nats'] for x in rows]
        if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in nll): raise ValueError('invalid nll')
        values[key]=sum(nll)/sum(sizes)/math.log(2)
    deltas={str(seed):values[('seqkd',seed,'c16')]-values[('seqkd',seed,'p16')] for seed in (1996,1997,1998)}
    ds=list(deltas.values())
    return {'panel_sha256':PANEL_SHA,'seqkd_c16_minus_p16_bpb_by_seed':deltas,'seqkd_mean_c16_minus_p16_bpb':statistics.mean(ds),'seqkd_se_c16_minus_p16_bpb':statistics.stdev(ds)/math.sqrt(len(ds)),'ce_only_seed1996_c16_minus_p16_bpb':values[('ce',1996,'c16')]-values[('ce',1996,'p16')],'seed1996_seqkd_minus_ce_bpb_by_tokenizer':{a:values[('seqkd',1996,a)]-values[('ce',1996,a)] for a in ('p16','c16')},'answer_bpb':{f'{kind}-{seed}-{arm}':v for (kind,seed,arm),v in values.items()},'note':'Exploratory; three paired seeds and one CE-only seed.'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    docs={}
    for kind,seed in [('seqkd',1996),('seqkd',1997),('seqkd',1998),('ce',1996)]:
        for arm in ('p16','c16'):
            stem=f'train-{("ce-only-" if kind=="ce" else "")}seed{seed}-long2000-{arm}'
            docs[(kind,seed,arm)]=json.loads((a.root/stem/'answer-bpb.json').read_text(encoding='utf-8'))
    result=compare(docs)
    with a.out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__': main()
