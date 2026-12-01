#!/usr/bin/env python3
"""UNCLEAN paired document bootstrap for two verified SCO-339 score receipts."""
import argparse,json,math,random
from pathlib import Path

def compare(a,b,n=10000,seed=339):
    if a.get('label')!='UNCLEAN' or b.get('label')!='UNCLEAN' or a.get('panel_manifest_sha256')!=b.get('panel_manifest_sha256') or a.get('policy')!=b.get('policy'):raise ValueError('incompatible receipt scope')
    aa=a['documents']; bykey={r['item_key_sha256']:r for r in b['documents']}
    if len(aa)!=499 or len(bykey)!=499 or len({r['item_key_sha256'] for r in aa})!=499:raise ValueError('document count/identity')
    pairs=[]
    for r in aa:
        s=bykey.pop(r['item_key_sha256'],None)
        if s is None or r['bytes']!=s['bytes'] or r['bytes']<=0:raise ValueError('document mismatch')
        if not all(math.isfinite(v) and v>=0 for v in (r['nll_nats'],s['nll_nats'])):raise ValueError('invalid NLL')
        pairs.append((r['bytes'],r['nll_nats'],s['nll_nats']))
    if bykey or sum(x[0] for x in pairs)!=2588362:raise ValueError('panel mismatch')
    def delta(rs):return math.fsum(x[2]-x[1] for x in rs)/(math.log(2)*sum(x[0] for x in rs))
    rng=random.Random(seed);vals=sorted(delta([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(n))
    return {'label':'UNCLEAN','baseline':a['arm'],'candidate':b['arm'],'delta_bits_per_byte':delta(pairs),'paired_bootstrap_95_percent':[vals[int(.025*(n-1))],vals[int(.975*(n-1))]],'seed':seed,'resamples':n,'documents':len(pairs)}
def main():
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=compare(json.loads(a.baseline.read_text()),json.loads(a.candidate.read_text()))
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
